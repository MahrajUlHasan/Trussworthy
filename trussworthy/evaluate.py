"""Score retrieval against the golden questions (hit@5, MRR@10, nDCG@5) and log the run to MLflow."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

import mlflow
from qdrant_client import QdrantClient

from trussworthy.retrieval import EMBEDDING_MODEL, build_index, load_rows, search

K = 5  # cut-off for hit and nDCG; MRR looks at the top 10


def relevant_ids(con: sqlite3.Connection, question: dict) -> set[str]:
    # The golden file is our own, trusted data: its SQL condition defines the right answers for each question.
    rows = con.execute(f"SELECT global_id FROM elements WHERE model_id = ? AND ({question['relevant']})", (question["model_id"],))
    return {r[0] for r in rows}


def score(ranked: list[str], relevant: set[str], k: int = K) -> dict:
    top = ranked[:k]
    dcg = sum(1 / math.log2(i + 2) for i, g in enumerate(top) if g in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "hit_at_5": float(any(g in relevant for g in top)),
        "mrr_at_10": next((1 / (i + 1) for i, g in enumerate(ranked[:10]) if g in relevant), 0.0),
        "ndcg_at_5": dcg / ideal if ideal else 0.0,
    }


def evaluate(client: QdrantClient, embedder, con: sqlite3.Connection, golden: list[dict]) -> list[dict]:
    results = []
    for q in golden:
        relevant = relevant_ids(con, q)
        hits = search(client, embedder, q["question"], q["model_id"], k=10)
        results.append({"id": q["id"], "model_id": q["model_id"], "question": q["question"], "relevant": len(relevant),
                        **score([h["global_id"] for h in hits], relevant), "top3": [h["text"][:100] for h in hits[:3]]})
    return results


def mean(results: list[dict], metric: str) -> float:
    return sum(r[metric] for r in results) / len(results)


def main() -> None:
    from fastembed import TextEmbedding

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/elements.db"))
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="fastembed embedding model to score")
    args = parser.parse_args()
    golden = [json.loads(line) for line in args.golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Searches never leave their model, so indexing only the golden models (about 1,000 cards) gives the same scores
    # as the full index, in a fraction of the time.
    rows = [r for r in load_rows(args.db) if r["model_id"] in {q["model_id"] for q in golden}]
    client, con, embedder = QdrantClient(":memory:"), sqlite3.connect(args.db), TextEmbedding(args.model)
    build_index(client, rows, embedder)
    results = evaluate(client, embedder, con, golden)
    client.close()
    con.close()

    metrics = ["hit_at_5", "mrr_at_10", "ndcg_at_5"]
    by_model = defaultdict(list)
    for r in results:
        by_model[r["model_id"]].append(r)
        print(f"{r['id']:7} hit {r['hit_at_5']:.0f}  rr {r['mrr_at_10']:.2f}  ndcg {r['ndcg_at_5']:.2f}  {r['question']}")
    mlflow.set_experiment("retrieval")
    with mlflow.start_run(run_name=args.model.split("/")[-1]):
        mlflow.log_params({"embedding_model": args.model, "questions": len(results), "search": "dense"})
        mlflow.log_metrics({m: mean(results, m) for m in metrics})
        for model_id, rs in by_model.items():  # the German models vs the English one
            mlflow.log_metrics({f"{m}.{model_id}": mean(rs, m) for m in metrics})
        mlflow.log_dict(results, "per_question.json")
    print("all:", "  ".join(f"{m} {mean(results, m):.3f}" for m in metrics))
    for model_id, rs in by_model.items():
        print(f"{model_id}:", "  ".join(f"{m} {mean(rs, m):.3f}" for m in metrics))


if __name__ == "__main__":
    main()
