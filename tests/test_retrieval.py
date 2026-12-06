import json
import math
import sqlite3
from functools import partial

import pytest
from conftest import element_row
from qdrant_client import QdrantClient

from trussworthy.evaluate import abstain_threshold, answer_metrics, evaluate, evaluate_answers, score
from trussworthy.ingest import SCHEMA
from trussworthy.retrieval import ABSTAIN_BELOW, build_index, card, rerank, retrieve, search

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


@pytest.mark.parametrize("hybrid", [False, True])
def test_search_stays_inside_one_model(fake_embedder, fake_sparse, hybrid):
    client = QdrantClient(":memory:")
    assert build_index(client, ROWS, fake_embedder, fake_sparse) == 3
    hits = search(client, fake_embedder, fake_sparse, "wood door", model_id="A", k=10, hybrid=hybrid)
    assert [h["global_id"] for h in hits] == ["d1", "w1"]  # model B's door is never returned
    assert build_index(client, ROWS, fake_embedder, fake_sparse) == 3  # rebuilding replaces the collection
    assert client.count("elements").count == 3


def test_rerank_and_retrieve(fake_embedder, fake_sparse, fake_reranker):
    hits = [{"global_id": "w1", "text": card(ROWS[0]), "score": 0.9}, {"global_id": "d1", "text": card(ROWS[1]), "score": 0.1}]
    top = rerank(fake_reranker, "front door made of wood", hits, k=1)
    assert [(h["global_id"], h["score"]) for h in top] == [("d1", 3.0)]  # shares "front", "door", "wood"; the score is replaced
    client = QdrantClient(":memory:")
    build_index(client, ROWS, fake_embedder, fake_sparse)
    assert [h["global_id"] for h in retrieve(client, fake_embedder, fake_sparse, fake_reranker, "wood door", "A", k=1)] == ["d1"]


def test_score():
    s = score(["a", "x", "b", "y", "z"], {"a", "b", "c"})
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # three relevant answers in the first three places
    assert s == pytest.approx({"hit_at_5": 1.0, "mrr_at_10": 1.0, "ndcg_at_5": (1 + 1 / math.log2(4)) / ideal})
    assert score(["x", "y", "a"], {"a"})["mrr_at_10"] == pytest.approx(1 / 3)
    assert score(["x", "y"], {"a"}) == {"hit_at_5": 0.0, "mrr_at_10": 0.0, "ndcg_at_5": 0.0}


def elements_db() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.execute(SCHEMA)
    con.executemany(f"INSERT INTO elements ({', '.join(ROWS[0])}) VALUES ({', '.join(':' + c for c in ROWS[0])})", ROWS)
    return con


def test_evaluate_uses_the_golden_sql(fake_embedder, fake_sparse):
    con = elements_db()
    client = QdrantClient(":memory:")
    build_index(client, ROWS, fake_embedder, fake_sparse)
    golden = [{"id": "q1", "model_id": "A", "question": "Where is the wooden door?", "relevant": "ifc_class = 'IfcDoor'"},
              {"id": "q2", "model_id": "A", "question": "Where is the elevator?", "relevant": None}]
    door, elevator = evaluate(partial(search, client, fake_embedder, fake_sparse), con, golden)
    assert (door["answerable"], door["relevant"], door["hit_at_5"], door["mrr_at_10"]) == (True, 1, 1.0, 1.0)
    assert (elevator["answerable"], elevator["relevant"], elevator["hit_at_5"]) == (False, 0, 0.0)


def test_abstain_threshold():
    results = [{"answerable": True, "top_score": s} for s in (0.9, 0.8, 0.3)] + [{"answerable": False, "top_score": s} for s in (0.5, 0.2)]
    # Answering 90% of 3 questions means all 3, so the cut-off is the lowest answerable score and catches only 0.2.
    assert abstain_threshold(results) == pytest.approx({"abstain_below": 0.3, "answered_rate": 1.0, "abstained_rate": 0.5})
    # Allowing one answerable question to be lost moves the cut-off to 0.8, which catches both unanswerable ones.
    assert abstain_threshold(results, min_answered=0.6) == pytest.approx(
        {"abstain_below": 0.8, "answered_rate": 2 / 3, "abstained_rate": 1.0})


def test_evaluate_answers():
    hits = [{**r, "text": card(r), "score": ABSTAIN_BELOW + 1} for r in ROWS[:2]]  # the wall and the front door

    def llm(system, user):
        return "There is no elevator." if "elevator" in user else "The door [E:d1], the wall [E:w1] and [E:made-up]."

    golden = [{"id": "q1", "model_id": "A", "question": "Where is the door?", "relevant": "ifc_class = 'IfcDoor'"},
              {"id": "q2", "model_id": "A", "question": "Where is the elevator?", "relevant": None}]
    door, elevator = evaluate_answers(lambda q, m: hits, llm, elements_db(), golden)
    assert (door["declined"], door["cited"], door["cited_correct"], door["invalid_citations"]) == (False, 2, 1, ["made-up"])
    assert (elevator["declined"], elevator["abstained"]) == (True, False)  # declined by the LLM, not by the gate
    assert answer_metrics([door, elevator]) == pytest.approx({"answered_rate": 1.0, "citation_precision": 0.5, "declined_rate": 1.0,
                                                              "gate_abstained_rate": 0.0, "invalid_citation_rate": 1 / 3})
