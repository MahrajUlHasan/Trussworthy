import json
import math
import sqlite3

import pytest
from conftest import element_row
from qdrant_client import QdrantClient

from trussworthy.evaluate import evaluate, score
from trussworthy.ingest import SCHEMA
from trussworthy.retrieval import build_index, card, search

ROWS = [
    element_row(global_id="w1", ifc_class="IfcWallStandardCase", name="Wall 1", storey="Level 1", materials="Concrete",
                length_m=5.0, width_m=0.2, height_m=3.0, n_openings=1,
                psets=json.dumps({"Pset_WallCommon": {"IsExternal": True, "FireRating": ""}, "Revit_Other": {"Warranty": "x"}})),
    element_row(global_id="d1", ifc_class="IfcDoor", name="Front door", storey="Level 1", materials="Wood", fills_opening=1),
    element_row(global_id="d2", model_id="B", ifc_class="IfcDoor", name="Wood door", materials="Wood", fills_opening=1),
]


def test_card():
    text = card(ROWS[0])
    assert text.startswith('wall (IfcWall) "Wall 1", on storey Level 1. Materials: Concrete. Size 5.00 x 0.20 x 3.00 m. Has 1 openings.')
    assert "Pset_WallCommon.IsExternal=True" in text
    assert "FireRating" not in text and "Warranty" not in text  # empty values and vendor property sets are left out
    assert card(element_row(ifc_class="IfcBuildingElementProxy")).startswith("building element proxy (IfcBuildingElementProxy)")


def test_search_stays_inside_one_model(fake_embedder):
    client = QdrantClient(":memory:")
    assert build_index(client, ROWS, fake_embedder) == 3
    hits = search(client, fake_embedder, "wood door", model_id="A", k=10)
    assert [h["global_id"] for h in hits] == ["d1", "w1"]  # model B's door is never returned
    assert build_index(client, ROWS, fake_embedder) == 3  # rebuilding replaces the collection
    assert client.count("elements").count == 3


def test_score():
    s = score(["a", "x", "b", "y", "z"], {"a", "b", "c"})
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # three relevant answers in the first three places
    assert s == pytest.approx({"hit_at_5": 1.0, "mrr_at_10": 1.0, "ndcg_at_5": (1 + 1 / math.log2(4)) / ideal})
    assert score(["x", "y", "a"], {"a"})["mrr_at_10"] == pytest.approx(1 / 3)
    assert score(["x", "y"], {"a"}) == {"hit_at_5": 0.0, "mrr_at_10": 0.0, "ndcg_at_5": 0.0}


def test_evaluate_uses_the_golden_sql(fake_embedder):
    con = sqlite3.connect(":memory:")
    con.execute(SCHEMA)
    con.executemany(f"INSERT INTO elements ({', '.join(ROWS[0])}) VALUES ({', '.join(':' + c for c in ROWS[0])})", ROWS)
    client = QdrantClient(":memory:")
    build_index(client, ROWS, fake_embedder)
    golden = [{"id": "q1", "model_id": "A", "question": "Where is the wooden door?", "relevant": "ifc_class = 'IfcDoor'"}]
    [result] = evaluate(client, fake_embedder, con, golden)
    assert (result["relevant"], result["hit_at_5"], result["mrr_at_10"]) == (1, 1.0, 1.0)
