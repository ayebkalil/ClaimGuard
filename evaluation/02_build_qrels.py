"""Build ClaimGuard qrels using the five-word matching functions from TP 05, 02-buidling_qrels.py."""

import json
import re
import sys
from pathlib import Path

# Ensure root directory is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from src.config import COLLECTION_NAME, QDRANT_URL, QDRANT_STORAGE_DIR
from src.ingestion import is_server_reachable

BENCHMARK_FILE = Path(__file__).resolve().parent / "questions.jsonl"
QRELS_FILE = Path(__file__).resolve().parent / "qrels.json"
N = 5  # a chunk must share at least N consecutive words with the passage


def words(text):
    return re.sub(r"\s+", " ", text).strip().split(" ")


def ngrams(text):
    w = words(text)
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def is_relevant(passage, chunk):
    return len(ngrams(passage) & ngrams(chunk)) > 0



def build_qrels():
    with BENCHMARK_FILE.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    client = (QdrantClient(url=QDRANT_URL) if is_server_reachable(QDRANT_URL)
              else QdrantClient(path=str(QDRANT_STORAGE_DIR)))
    qrels = {}
    try:
        for q in questions:
            # ClaimGuard questions identify the PDF by filename. Some also specify a page.
            conditions = [FieldCondition(key="metadata.source_file", match=MatchValue(value=q["source"]))]
            if "page" in q:
                conditions.append(FieldCondition(key="metadata.page", match=MatchValue(value=q["page"])))
            flt = Filter(must=conditions)
            relevant = []
            offset = None
            while True:
                chunks, offset = client.scroll(
                    COLLECTION_NAME, scroll_filter=flt, limit=100, offset=offset, with_payload=True
                )
                relevant.extend(
                    str(c.id) for c in chunks if is_relevant(q["passage"], c.payload["page_content"])
                )
                if offset is None:
                    break
            qrels[q["query_id"]] = relevant
            if not relevant:
                print("No relevant chunk found for", q["query_id"])
    finally:
        client.close()

    matched = sum(bool(ids) for ids in qrels.values())
    if not matched:
        raise ValueError("No matching policy chunks. Check the collection and question sources.")
    QRELS_FILE.write_text(json.dumps(qrels, indent=2) + "\n", encoding="utf-8")
    print(f"Saved qrels for {matched}/{len(questions)} questions to {QRELS_FILE}")


if __name__ == "__main__":
    build_qrels()
