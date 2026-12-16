"""Evaluate ClaimGuard retrieval using TP 05, 03-benchmarking_retrieval.ipynb."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient

from src.config import COLLECTION_NAME, QDRANT_URL, QDRANT_STORAGE_DIR, BENCHMARK_DIR
from src.ingestion import get_embedding_models, is_server_reachable
from src.reranker import get_reranker

BENCHMARK_FILE = BENCHMARK_DIR / "questions.jsonl"
QRELS_FILE = BENCHMARK_DIR / "qrels.json"
REPORT_FILE = BENCHMARK_DIR / "benchmark_results.json"
N_CANDIDATES = 20


def precision(k:int, q_rels:list, q_ret:list) -> float:
    cpt = 0
    for doc in q_ret[:k]:
        if doc in q_rels:
            cpt += 1
    return cpt / k

def recall(k:int, q_rels:list, q_ret:list) -> float:
    cpt = 0
    for doc in q_ret[:k]:
        if doc in q_rels:
            cpt += 1
    return cpt / len(q_rels) if q_rels else 0


def reciprocal_rank(relevant_ids: list[str], retrieved_ids: list[str]) -> float:
    """Calculates Reciprocal Rank (1/rank of first hit) for MRR calculation."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def run_benchmark(k_values=(1, 3, 5, 10)):
    if not k_values or min(k_values) < 1:
        raise ValueError("Supply positive retrieval cutoffs.")
    with BENCHMARK_FILE.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    qrels = json.loads(QRELS_FILE.read_text(encoding="utf-8"))
    if any(q["query_id"] not in qrels for q in questions):
        raise ValueError("Missing question IDs. Run evaluation/02_build_qrels.py first.")
    judged = [q for q in questions if qrels[q["query_id"]]]
    if not judged:
        raise ValueError("No judged questions. Run evaluation/02_build_qrels.py first.")
    print(f"Evaluating {len(judged)} of {len(questions)} questions with matching reference chunks.")

    dense_embeddings, sparse_embeddings = get_embedding_models()
    reranker = get_reranker()
    client = (QdrantClient(url=QDRANT_URL) if is_server_reachable(QDRANT_URL)
              else QdrantClient(path=str(QDRANT_STORAGE_DIR)))
    results = {}
    try:
        ref_ids = {i for q in judged for i in qrels[q["query_id"]]}
        if len(client.retrieve(COLLECTION_NAME, list(ref_ids), with_payload=False)) != len(ref_ids):
            raise ValueError("The index has changed. Run evaluation/02_build_qrels.py first.")
        # Share a client across strategies so local storage is opened only once.
        stores = {
            mode: QdrantVectorStore(
                client=client, embedding=dense_embeddings, sparse_embedding=sparse_embeddings,
                retrieval_mode=mode, collection_name=COLLECTION_NAME,
            )
            for mode in [RetrievalMode.DENSE, RetrievalMode.SPARSE, RetrievalMode.HYBRID]
        }
        for mode, store in stores.items():
            label = {RetrievalMode.DENSE: "Dense", RetrievalMode.SPARSE: "Sparse (BM25)",
                     RetrievalMode.HYBRID: "Hybrid (Dense + BM25)"}[mode]
            reranked_label = ("Hybrid + Cross-Encoder Reranker" if mode == RetrievalMode.HYBRID
                              else f"{label} + Cross-Encoder Reranker")
            print(f"Evaluating {label} with and without reranking...", flush=True)
            for name in (label, reranked_label):
                results[name] = {"MRR": 0.0, "Metrics": {
                    f"{metric}@{k}": 0.0 for k in k_values for metric in ("Precision", "Recall")
                }}
            for q in judged:
                query = q["question"]
                q_rels = qrels[q["query_id"]]
                documents = store.similarity_search(query, k=max(N_CANDIDATES, max(k_values)))
                ranked = reranker.rerank(query, documents, top_n=max(k_values))
                for name, docs in ((label, documents), (reranked_label, ranked)):
                    q_ret = [str(doc.id or doc.metadata["_id"]) for doc in docs[:max(k_values)]]
                    result = results[name]
                    result["MRR"] += reciprocal_rank(q_rels, q_ret)
                    for k in k_values:
                        result["Metrics"][f"Precision@{k}"] += precision(k, q_rels, q_ret)
                        result["Metrics"][f"Recall@{k}"] += recall(k, q_rels, q_ret)
    finally:
        client.close()

    for result in results.values():
        result["MRR"] = round(result["MRR"] / len(judged), 4)
        result["Metrics"] = {key: round(value / len(judged), 4)
                             for key, value in result["Metrics"].items()}
        result["Judged Questions"] = len(judged)
    print(pd.DataFrame({name: {"MRR": r["MRR"], **r["Metrics"]}
                        for name, r in results.items()}).T.to_string())
    REPORT_FILE.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_benchmark()
