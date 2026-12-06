"""Turn every element into a short text card, embed the cards, and search them in a local Qdrant index."""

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


def build_index(client: QdrantClient, rows: list[dict], embedder, batch: int = 256) -> int:
    """(Re)create the collection with one point per element. `embedder` has fastembed's passage_embed/query_embed."""
    texts = [card(r) for r in rows]
    vectors = list(embedder.passage_embed(texts))
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r['model_id']}/{r['global_id']}")),  # stable id, so re-indexing overwrites
            vector=list(map(float, v)),
            payload={"model_id": r["model_id"], "global_id": r["global_id"], "ifc_class": r["ifc_class"],
                     "storey": r["storey"], "text": t},
        )
        for r, t, v in zip(rows, texts, vectors)
    ]
    for i in range(0, len(points), batch):
        client.upsert(COLLECTION, points[i:i + batch])
    return len(points)


def search(client: QdrantClient, embedder, question: str, model_id: str, k: int = 10) -> list[dict]:
    """The k cards of one model most similar to the question, best first."""
    vector = list(map(float, next(iter(embedder.query_embed(question)))))
    only_model = models.Filter(must=[models.FieldCondition(key="model_id", match=models.MatchValue(value=model_id))])
    hits = client.query_points(COLLECTION, query=vector, query_filter=only_model, limit=k, with_payload=True).points
    return [{**h.payload, "score": h.score} for h in hits]


def load_rows(db_path: Path) -> list[dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM elements")]
    con.close()
    return rows


def main() -> None:
    from fastembed import TextEmbedding  # imported here so tests and the API don't load the model unless needed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/elements.db"))
    parser.add_argument("--index", type=Path, default=Path("data/qdrant"))
    args = parser.parse_args()
    # Qdrant's local mode on Windows can't delete a collection whose files it holds open, and then silently reloads the
    # old points into the "new" collection. Rebuilding from an empty folder avoids that; a Qdrant server doesn't need it.
    if args.index.exists():
        shutil.rmtree(args.index)
    client = QdrantClient(path=str(args.index))
    print(f"indexed {build_index(client, load_rows(args.db), TextEmbedding(EMBEDDING_MODEL))} elements into {args.index}")
    client.close()


if __name__ == "__main__":
    main()
