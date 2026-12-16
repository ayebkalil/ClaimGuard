"""TP 05 Ragas judge. Reuse saved generations to avoid repeating model calls."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")

from openai import AsyncOpenAI
from ragas.cache import DiskCacheBackend
from ragas.embeddings import HuggingFaceEmbeddings as RagasEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)

client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    max_retries=3,
)

judge = llm_factory(
    "openai/gpt-oss-120b",
    provider="openai",
    client=client,
    cache=DiskCacheBackend(".ragas_cache"),
    max_tokens=4096,
)

faithfulness = Faithfulness(llm=judge)
answer_relevancy = AnswerRelevancy(llm=judge, embeddings=RagasEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2"))
context_precision = ContextPrecision(llm=judge)
context_recall = ContextRecall(llm=judge)
factual_correctness = FactualCorrectness(llm=judge)

async def main(limit):
    rows = []
    results = json.loads((HERE / "generation_results.json").read_text(encoding="utf-8"))
    for q in pd.DataFrame(results).head(limit).itertuples():
        contexts = q.contexts
        answer = q.answer
        row = {"query_id": q.query_id, "question": q.question, "answer": answer, "reference": q.reference}
        try:
            row["context_precision"] = (await context_precision.ascore(user_input=q.question, reference=q.reference, retrieved_contexts=contexts)).value
        except Exception as exc:
            print(q.query_id, "context_precision", type(exc).__name__, flush=True)
        try:
            row["context_recall"] = (await context_recall.ascore(user_input=q.question, retrieved_contexts=contexts, reference=q.reference)).value
        except Exception as exc:
            print(q.query_id, "context_recall", type(exc).__name__, flush=True)
        try:
            row["faithfulness"] = (await faithfulness.ascore(user_input=q.question, response=answer, retrieved_contexts=contexts)).value
        except Exception as exc:
            print(q.query_id, "faithfulness", type(exc).__name__, flush=True)
        try:
            row["answer_relevancy"] = (await answer_relevancy.ascore(user_input=q.question, response=answer)).value
        except Exception as exc:
            print(q.query_id, "answer_relevancy", type(exc).__name__, flush=True)
        try:
            row["factual_correctness"] = (await factual_correctness.ascore(response=answer, reference=q.reference)).value
        except Exception as exc:
            print(q.query_id, "factual_correctness", type(exc).__name__, flush=True)
        rows.append(row)
        print(q.query_id, list(row)[4:], flush=True)
        pd.DataFrame(rows).to_csv(HERE / "ragas_results.csv", index=False)

    results = pd.DataFrame(rows)
    metrics = ["context_precision", "context_recall", "faithfulness", "answer_relevancy", "factual_correctness"]
    print(results.reindex(columns=metrics).agg(["count", "mean"]).T)
    await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2, help="TP 05 uses two questions to limit Groq calls")
    asyncio.run(main(parser.parse_args().limit))
