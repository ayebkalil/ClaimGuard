"""TP 05 Ragas judge. Reuse saved generations to avoid repeating model calls."""
import argparse
import asyncio
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from src.config import GROQ_API_KEY
from src.groq_client import GroqFallback
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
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


auth = GroqFallback()


async def wait_for_quota(response):
    # The SDK retries short delays. Daily quota refills can take longer than a minute.
    if response.status_code == 429 and not auth.can_switch(response.request):
        delay = response.headers.get("retry-after", "")
        seconds = float(delay) if delay.replace(".", "", 1).isdigit() else 60
        if seconds > 60:
            await response.aread()
            print(f"Groq quota reached. Waiting {seconds:.0f} seconds.", flush=True)
            await asyncio.sleep(seconds + 1)


client = AsyncOpenAI(
    http_client=DefaultAsyncHttpxClient(auth=auth, event_hooks={"response": [wait_for_quota]}),
    api_key=GROQ_API_KEY,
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


METRICS = ["context_precision", "context_recall", "faithfulness", "answer_relevancy", "factual_correctness"]
OUTPUT = HERE / "ragas_results.csv"


def evaluations(q):
    # Same TP 05 metrics and inputs. Build each coroutine only when its turn comes.
    return {
        "context_precision": lambda: context_precision.ascore(user_input=q["question"], reference=q["reference"], retrieved_contexts=q["contexts"]),
        "context_recall": lambda: context_recall.ascore(user_input=q["question"], retrieved_contexts=q["contexts"], reference=q["reference"]),
        "faithfulness": lambda: faithfulness.ascore(user_input=q["question"], response=q["answer"], retrieved_contexts=q["contexts"]),
        "answer_relevancy": lambda: answer_relevancy.ascore(user_input=q["question"], response=q["answer"]),
        "factual_correctness": lambda: factual_correctness.ascore(response=q["answer"], reference=q["reference"]),
    }


async def main(limit):
    results = json.loads((HERE / "generation_results.json").read_text(encoding="utf-8"))
    previous = {}
    if OUTPUT.exists():
        previous = pd.read_csv(OUTPUT, keep_default_na=False, float_precision="round_trip").set_index("query_id").to_dict("index")

    rows = []
    for q in results:
        row = {k: q[k] for k in ("query_id", "question", "answer", "reference")}
        # Invalidate old scores if the question, answer, reference or retrieved passages change.
        row["input_hash"] = hashlib.sha256(json.dumps([row, q["contexts"]], sort_keys=True).encode()).hexdigest()
        old = previous.get(q["query_id"], {})
        if old.get("input_hash") == row["input_hash"]:
            row.update({k: v for k, v in old.items() if v != ""})
        rows.append(row)

    def save():
        tmp = OUTPUT.with_suffix(".tmp")
        df = pd.DataFrame(rows)
        for key in METRICS:
            if key not in df:
                df[key] = None
        df.to_csv(tmp, index=False)
        tmp.replace(OUTPUT)

        # A pending or failed metric is not a zero. Each mean has its own denominator.
        scores = df[METRICS].apply(pd.to_numeric)
        summary = scores.agg(["count", "mean"]).T
        summary["count"] = summary["count"].astype(int)
        summary["failed"] = [df[key + "_error"].count() if key + "_error" in df else 0 for key in METRICS]
        summary["pending"] = len(rows) - summary["count"] - summary["failed"]
        summary.to_csv(HERE / "ragas_summary.csv", index_label="metric", float_format="%.6f")

    save()
    try:
        for q, row in zip(results[:limit], rows):
            for name, score in evaluations(q).items():
                if row.get(name, "") != "":
                    continue
                try:
                    value = float((await score()).value)
                    if not math.isfinite(value):
                        raise ValueError("Non-finite score")
                    row[name] = value
                    row.pop(name + "_error", None)
                    print(q["query_id"], name, round(value, 4), flush=True)
                except Exception as exc:
                    row[name + "_error"] = type(exc).__name__
                    print(q["query_id"], name, type(exc).__name__, flush=True)
                save()
            print(q["query_id"], [round(float(row[k]), 3) if row.get(k, "") != "" else None for k in METRICS], flush=True)
    finally:
        await client.close()
        scores = pd.read_csv(OUTPUT)[METRICS].head(limit)
        print(scores.agg(["count", "mean"]).T)
        print("Missing scores", scores.isna().sum().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=52, help="Number of questions to evaluate. Use 2 for the TP sample.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Choose a positive limit.")
    asyncio.run(main(args.limit))
