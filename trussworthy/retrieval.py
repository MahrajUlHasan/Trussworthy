"""Turn every element into a short text card, index the cards by meaning (dense vectors) and by keywords (BM25) in a
local Qdrant index, and search them."""

import argparse
import json
import re
import shutil
import sqlite3
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

COLLECTION = "elements"
EMBEDDING_MODEL = "jinaai/jina-embeddings-v2-base-de"  # German-English; best on eval/golden.jsonl, see README
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "jinaai/jina-reranker-v2-base-multilingual"
CANDIDATES = 30  # hybrid hits the reranker rescores
ABSTAIN_BELOW = -2.17  # best reranker score under which /ask answers "not enough evidence"; from evaluate.py, rounded down
PSET_CHARS = 400  # standard property sets can be long, and a long tail of properties dilutes the card's vector


def card(row: dict) -> str:
    """A readable description of one element: the text that gets embedded and later cited."""
    code = re.sub(r"(StandardCase|ElementedCase)$", "", row["ifc_class"])
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", code.removeprefix("Ifc")).lower()  # embedding models read "stair", not "IfcStair"
    parts = [f"{words} ({code}) \"{row['name'] or ''}\""]
    if row["type_name"]:
        parts.append(f"type \"{row['type_name']}\"")
    if row["storey"]:
        parts.append(f"on storey {row['storey']}")
    text = ", ".join(parts) + "."
    if row["materials"]:
        text += f" Materials: {row['materials']}."
    if row["length_m"] is not None:
        text += f" Size {row['length_m']:.2f} x {row['width_m']:.2f} x {row['height_m']:.2f} m."
    if row["fills_opening"]:
        text += " Fills an opening."
    if row["n_openings"]:
        text += f" Has {row['n_openings']} openings."
    if row["n_parts"]:
        text += f" Assembly of {row['n_parts']} parts."
    if row["part_of_assembly"]:
        text += " Part of an assembly."
    # Only standard IFC property sets (Pset_*): authoring tools add long vendor-specific sets that bury the useful values.
    props = [f"{name}.{key}={value}" for name, values in json.loads(row["psets"]).items() if name.startswith("Pset_")
             for key, value in values.items() if value not in (None, "")]
    if props:
        text += " Properties: " + "; ".join(props)[:PSET_CHARS]
    return text


def _sparse(embedding) -> models.SparseVector:
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def build_index(client: QdrantClient, rows: list[dict], dense, sparse, batch: int = 256) -> int:
    """(Re)create the collection with one point per element, holding a dense and a BM25 vector.

    `dense` and `sparse` have fastembed's passage_embed/query_embed (TextEmbedding and SparseTextEmbedding)."""
    texts = [card(r) for r in rows]
    dense_vectors, sparse_vectors = list(dense.passage_embed(texts)), list(sparse.passage_embed(texts))
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=len(dense_vectors[0]), distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},  # Qdrant adds BM25's IDF
    )
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r['model_id']}/{r['global_id']}")),  # stable id, so re-indexing overwrites
            vector={"dense": list(map(float, d)), "bm25": _sparse(s)},
            payload={"model_id": r["model_id"], "global_id": r["global_id"], "ifc_class": r["ifc_class"],
                     "storey": r["storey"], "text": t},
        )
        for r, t, d, s in zip(rows, texts, dense_vectors, sparse_vectors)
    ]
    for i in range(0, len(points), batch):
        client.upsert(COLLECTION, points[i:i + batch])
    return len(points)


def search(client: QdrantClient, dense, sparse, question: str, model_id: str, k: int = 10, hybrid: bool = True) -> list[dict]:
    """The k cards of one model that best match the question, best first: by meaning alone, or by meaning and keywords
    fused with Reciprocal Rank Fusion (RRF)."""
    only_model = models.Filter(must=[models.FieldCondition(key="model_id", match=models.MatchValue(value=model_id))])
    vector = list(map(float, next(iter(dense.query_embed(question)))))
    prefetch = [models.Prefetch(query=vector, using="dense", filter=only_model, limit=k)]
    keywords = next(iter(sparse.query_embed(question))) if hybrid else None
    if keywords is not None and len(keywords.indices):  # a question of stop words only ("what is it?") has no keywords
        prefetch.append(models.Prefetch(query=_sparse(keywords), using="bm25", filter=only_model, limit=k))
    if len(prefetch) == 1:
        hits = client.query_points(COLLECTION, query=vector, using="dense", query_filter=only_model, limit=k).points
    else:
        hits = client.query_points(COLLECTION, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF), limit=k).points
    return [{**h.payload, "score": h.score} for h in hits]


def rerank(reranker, question: str, hits: list[dict], k: int) -> list[dict]:
    """Rescore hits with a cross-encoder, which reads question and card together; keep the best k.

    The reranker's score replaces the search score, so it can serve as the confidence for abstaining."""
    scores = list(reranker.rerank(question, [h["text"] for h in hits]))
    ranked = sorted(zip(scores, hits), key=lambda pair: pair[0], reverse=True)[:k]
    return [{**h, "score": float(s)} for s, h in ranked]


def retrieve(client: QdrantClient, dense, sparse, reranker, question: str, model_id: str, k: int = 6) -> list[dict]:
    """The full pipeline: hybrid search for CANDIDATES cards, reranked, best k kept."""
    return rerank(reranker, question, search(client, dense, sparse, question, model_id, k=CANDIDATES), k)


def load_rows(db_path: Path) -> list[dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM elements")]
    con.close()
    return rows


def main() -> None:
    from fastembed import SparseTextEmbedding, TextEmbedding  # imported here so tests don't load models

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/elements.db"))
    parser.add_argument("--index", type=Path, default=Path("data/qdrant"))
    args = parser.parse_args()
    # Qdrant's local mode on Windows can't delete a collection whose files it holds open, and then silently reloads the
    # old points into the "new" collection. Rebuilding from an empty folder avoids that; a Qdrant server doesn't need it.
    if args.index.exists():
        shutil.rmtree(args.index)
    client = QdrantClient(path=str(args.index))
    n = build_index(client, load_rows(args.db), TextEmbedding(EMBEDDING_MODEL), SparseTextEmbedding(SPARSE_MODEL))
    print(f"indexed {n} elements into {args.index}")
    client.close()


if __name__ == "__main__":
    main()
