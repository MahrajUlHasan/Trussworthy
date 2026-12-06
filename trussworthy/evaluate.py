"""Score retrieval against the golden questions and log one MLflow run per search setup (the ablation).

Retrieval is scored with hit@5, MRR@10 and nDCG@5 on the questions the model can answer. Questions it can't answer
(`"relevant": null`) test abstaining: the best hit's score should be low for them and high for the others.
"""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from functools import partial
from pathlib import Path

import mlflow
from qdrant_client import QdrantClient

from trussworthy.ask import LLM_MODEL, ask, gemini
from trussworthy.retrieval import (
    CANDIDATES,
    EMBEDDING_MODEL,
    RERANK_MODEL,
    SPARSE_MODEL,
    build_index,
    load_rows,
    rerank,
    retrieve,
    search,
)

K = 5  # cut-off for hit and nDCG; MRR looks at the top 10
METRICS = ["hit_at_5", "mrr_at_10", "ndcg_at_5"]


def relevant_ids(con: sqlite3.Connection, question: dict) -> set[str]:
    if question["relevant"] is None:  # nothing in this model answers the question
        return set()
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


def evaluate(retrieve, con: sqlite3.Connection, golden: list[dict]) -> list[dict]:
    """`retrieve(question, model_id)` returns hits (dicts with global_id, text and score), best first."""
    results = []
    for q in golden:
        relevant = relevant_ids(con, q)
        hits = retrieve(q["question"], q["model_id"])
        results.append({"id": q["id"], "model_id": q["model_id"], "question": q["question"],
                        "answerable": q["relevant"] is not None, "relevant": len(relevant),
                        "top_score": hits[0]["score"] if hits else float("-inf"),
                        **score([h["global_id"] for h in hits], relevant), "top3": [h["text"][:100] for h in hits[:3]]})
    return results


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def abstain_threshold(results: list[dict], min_answered: float = 0.9) -> dict:
    """The highest top-score cut-off that still lets at least `min_answered` of the answerable questions through.

    Top scores overlap between answerable and unanswerable questions, so a cut-off that blocks every unanswerable one
    also blocks a third of the good ones. The gate is therefore lenient: it only catches clearly irrelevant results and
    leaves the rest to the LLM, which is told to say when the cards don't answer the question."""
    can = sorted((r["top_score"] for r in results if r["answerable"]), reverse=True)
    cannot = [r["top_score"] for r in results if not r["answerable"]]
    cut = can[math.ceil(min_answered * len(can)) - 1]  # the score of the last question that must still get an answer
    return {"abstain_below": cut, "answered_rate": mean(s >= cut for s in can), "abstained_rate": mean(s < cut for s in cannot)}


def evaluate_answers(retrieve, llm, con: sqlite3.Connection, golden: list[dict]) -> list[dict]:
    """Run each golden question through /ask's logic and check the elements the answer cites against the golden SQL."""
    results = []
    for q in golden:
        relevant = relevant_ids(con, q)
        out = ask(q["question"], q["model_id"], retrieve, llm)
        cited = {c["global_id"] for c in out["citations"]}
        results.append({"id": q["id"], "model_id": q["model_id"], "question": q["question"],
                        "answerable": q["relevant"] is not None, "abstained": out["abstained"],
                        "declined": not cited,  # the gate abstained, or the LLM answered without citing any element
                        "cited": len(cited), "cited_correct": len(cited & relevant),
                        "invalid_citations": out["invalid_citations"], "answer": out["answer"]})
    return results


def answer_metrics(results: list[dict]) -> dict:
    can, cannot = [r for r in results if r["answerable"]], [r for r in results if not r["answerable"]]
    citations = sum(r["cited"] + len(r["invalid_citations"]) for r in results)
    return {
        "answered_rate": mean(not r["declined"] for r in can),
        # Of the elements an answer cites, the share that are right answers by the golden SQL.
        "citation_precision": mean(r["cited_correct"] / r["cited"] for r in can if r["cited"]),
        "declined_rate": mean(r["declined"] for r in cannot),
        "gate_abstained_rate": mean(r["abstained"] for r in cannot),
        "invalid_citation_rate": sum(len(r["invalid_citations"]) for r in results) / citations if citations else 0.0,
    }


def main() -> None:
    from fastembed import SparseTextEmbedding, TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/elements.db"))
    parser.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="fastembed embedding model")
    parser.add_argument("--rerankers", nargs="*", default=[RERANK_MODEL], help="fastembed cross-encoders to compare")
    parser.add_argument("--answers", action="store_true", help="instead of the ablation, answer every question with the "
                        f"full pipeline and {LLM_MODEL} (one LLM call per question; needs GEMINI_API_KEY)")
    args = parser.parse_args()
    golden = [json.loads(line) for line in args.golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Searches never leave their model, so indexing only the golden models (about 1,000 cards) gives the same scores
    # as the full index, in a fraction of the time.
    rows = [r for r in load_rows(args.db) if r["model_id"] in {q["model_id"] for q in golden}]
    client, con = QdrantClient(":memory:"), sqlite3.connect(args.db)
    dense, sparse = TextEmbedding(args.model), SparseTextEmbedding(SPARSE_MODEL)
    build_index(client, rows, dense, sparse)
    mlflow.set_experiment("retrieval")

    if args.answers:
        results = evaluate_answers(partial(retrieve, client, dense, sparse, TextCrossEncoder(RERANK_MODEL)), gemini, con, golden)
        with mlflow.start_run(run_name=f"answers ({LLM_MODEL})"):
            mlflow.log_params({"embedding_model": args.model, "reranker": RERANK_MODEL, "llm": LLM_MODEL})
            mlflow.log_metrics(answer_metrics(results))
            mlflow.log_dict(results, "answers.json")
        for r in results:
            print(f"{r['id']:7} {'answerable' if r['answerable'] else 'no answer '} declined={r['declined']:d} "
                  f"cited {r['cited_correct']}/{r['cited']} invalid {len(r['invalid_citations'])}  {r['answer'][:90]!r}")
        print(answer_metrics(results))
        return

    table = {}
    for search_mode, reranker in [("dense", "none"), ("hybrid", "none")] + [("hybrid", name) for name in args.rerankers]:
        if reranker == "none":
            search_fn = partial(search, client, dense, sparse, hybrid=search_mode == "hybrid")
        else:
            cross_encoder = TextCrossEncoder(reranker)  # loaded only when its turn comes; the big ones take ~1 GB

            def search_fn(q, m, cross_encoder=cross_encoder):
                return rerank(cross_encoder, q, search(client, dense, sparse, q, m, k=CANDIDATES), k=10)
        results = evaluate(search_fn, con, golden)
        answerable = [r for r in results if r["answerable"]]
        by_model = defaultdict(list)
        for r in answerable:
            by_model[r["model_id"]].append(r)
        label = search_mode if reranker == "none" else f"{search_mode} + {reranker.split('/')[-1]}"
        with mlflow.start_run(run_name=label):
            mlflow.log_params({"embedding_model": args.model, "search": search_mode, "reranker": reranker,
                               "questions": len(answerable), "unanswerable": len(results) - len(answerable)})
            mlflow.log_metrics({m: mean(r[m] for r in answerable) for m in METRICS})
            for model_id, rs in by_model.items():  # the German models vs the English one
                mlflow.log_metrics({f"{m}.{model_id}": mean(r[m] for r in rs) for m in METRICS})
            gate = abstain_threshold(results)
            mlflow.log_metrics(gate)
            mlflow.log_dict(results, "per_question.json")
        table[label] = results
        print(f"{label}:", "  ".join(f"{m} {mean(r[m] for r in answerable):.3f}" for m in METRICS),
              f" | abstain below {gate['abstain_below']:.3f}: answers {gate['answered_rate']:.0%} of answerable,"
              f" abstains on {gate['abstained_rate']:.0%} of unanswerable")
        for model_id, rs in by_model.items():
            print(f"   {model_id}:", "  ".join(f"{m} {mean(r[m] for r in rs):.3f}" for m in METRICS))
    print("\nhit@5 per question (columns: " + " | ".join(table) + "), then the last setup's top score")
    for i, q in enumerate(golden):
        print(f"{q['id']:7}", " ".join(f"{t[i]['hit_at_5']:.0f}" if t[i]["answerable"] else "-" for t in table.values()),
              f"{list(table.values())[-1][i]['top_score']:7.3f}", q["question"])
    client.close()
    con.close()


if __name__ == "__main__":
    main()
