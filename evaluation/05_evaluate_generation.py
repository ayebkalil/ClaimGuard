"""Run the TP 05 generation prompt against the same questions as retrieval."""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from numpy import dot
from numpy.linalg import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BASE_EMBEDDING_MODEL, BENCHMARK_DIR, GROQ_MODEL_NAME, TOP_N_RERANK
from src.generation import generate
from src.retriever import get_retriever

RESULTS = BENCHMARK_DIR / "generation_results.json"


def score_answer(answer, reference, model):
    """Unordered word-set F1 and cosine similarity to the reference answer."""
    predicted = set(re.findall(r"\w+", answer.lower()))
    expected = set(re.findall(r"\w+", reference.lower()))
    f1 = 2 * len(predicted & expected) / max(1, len(predicted) + len(expected))
    a, b = model.embed_documents([answer, reference])
    cosine = dot(a, b) / (norm(a) * norm(b))
    return {"word_f1": round(f1, 5), "cosine": round(float(cosine), 5)}


def scoring_model():
    """Keep the evaluation metric fixed when changing the retriever."""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=BASE_EMBEDDING_MODEL)


def rescore_saved(questions):
    """A reference edit must not change retrieval, model output or the prompt."""
    model = scoring_model()
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    for row, q in zip(rows, questions.itertuples(), strict=True):
        if row["query_id"] != q.query_id or row["question"] != q.question:
            raise ValueError(f"Saved generation does not match {q.query_id}")
        row.update(reference=q.answer, **score_answer(row["answer"], q.answer, model))
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(RESULTS)
    print(pd.DataFrame(rows)[["word_f1", "cosine"]].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescore", action="store_true", help="Score the saved answers against revised references")
    args = parser.parse_args()
    questions = pd.read_json(BENCHMARK_DIR / "questions.jsonl", lines=True)
    if args.rescore:
        return rescore_saved(questions)
    model = scoring_model()
    retriever = get_retriever()
    saved = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []
    previous = {row["query_id"]: row for row in saved}
    rows = []
    try:
        for q in questions.itertuples():
            docs = retriever.retrieve(q.question, top_n=TOP_N_RERANK)
            contexts = [doc.page_content for doc in docs]
            row = dict(query_id=q.query_id, question=q.question, reference=q.answer,
                       model=GROQ_MODEL_NAME, contexts=contexts,
                       sources=[doc.metadata["source_file"] for doc in docs])
            cached = previous.get(q.query_id, {})
            if all(cached.get(key) == value for key, value in row.items() if key != "reference"):
                answer = cached["answer"]
            else:
                answer = generate(q.question, contexts)
            if not answer.strip():
                raise ValueError(f"Empty generation for {q.query_id}")
            row.update(answer=answer, **score_answer(answer, q.answer, model))
            rows.append(row)
            # Checkpoint each answer in case Groq reaches a rate limit.
            previous[q.query_id] = row
            tmp = RESULTS.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(previous.values()), indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(RESULTS)
            print(q.query_id, row["word_f1"], row["cosine"], flush=True)
    finally:
        retriever.vector_store.client.close()
    print(pd.DataFrame(rows)[["word_f1", "cosine"]].mean())


if __name__ == "__main__":
    main()
