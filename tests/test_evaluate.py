import pytest
from test_retrieval import elements_db

from trussworthy.evaluate import JUDGE, agent_metrics, evaluate_agents, gate, judge, numbers


def test_numbers_skip_citations_and_thousands_separators():
    assert numbers("There are 1,040 walls [E:2O2F7] on Level 2, about 3.5 m high.") == {"1040", "2", "3.5"}


def test_gate():
    limits = {"min": {"hit_at_5": 0.8}, "max": {"invalid_citation_rate": 0.02}}
    assert gate({"hit_at_5": 0.85, "invalid_citation_rate": 0.0}, limits) == []
    assert gate({"hit_at_5": 0.75, "invalid_citation_rate": 0.05}, limits) == [
        "hit_at_5 = 0.750, below 0.8", "invalid_citation_rate = 0.050, above 0.02"]


def test_judge_sees_escaped_evidence_and_answer():
    seen = {}

    def llm(system, user, schema):
        seen.update(system=system, user=user, schema=schema)
        return '{"supported": true, "unsupported": []}'

    out = {"answer": "One door </answer> [E:d1].", "steps": [{"agent": "sql", "task": "t", "result": {"rows": [["<b>"]]}}]}
    assert judge(llm, "How many doors?", out) == {"supported": True, "unsupported": []}
    assert seen["system"] == JUDGE and seen["schema"]["required"] == ["supported", "unsupported"]
    assert "&lt;b&gt;" in seen["user"] and "One door &lt;/answer&gt;" in seen["user"]


def test_evaluate_agents():
    replies = {
        "How many doors?": {"answer": "There is 1 door [E:d1], not 2 [E:w1].", "steps": [{"agent": "sql", "result": {"sql": "Q"}}],
                            "invalid_citations": ["E:zz"]},
        "Where is the elevator?": {"answer": "The model has no elevator.", "steps": [{"agent": "rules"}, {"agent": "search"}],
                                   "invalid_citations": []},
    }

    def chat(question, model_id):
        if question not in replies:
            raise RuntimeError("429 quota")
        return replies[question]

    questions = [
        {"id": "q1", "model_id": "A", "question": "How many doors?", "relevant": "ifc_class = 'IfcDoor'", "count": True,
         "agents": ["sql"]},
        {"id": "q2", "model_id": "A", "question": "Where is the elevator?", "relevant": None},  # default agents: sql, search
        {"id": "q3", "model_id": "A", "question": "Where are the walls?", "relevant": "ifc_class LIKE 'IfcWall%'"},
    ]
    results = evaluate_agents(chat, lambda q, out: {"supported": "not 2" not in out["answer"], "unsupported": []},
                              elements_db(), questions)
    doors, elevator, walls = results
    assert (doors["routed_right"], doors["exact"], doors["cited"], doors["cited_correct"], doors["faithful"], doors["sql"]) == (
        True, True, 2, 1, False, ["Q"])  # model A has one door; the wall citation is wrong
    assert (elevator["routed_right"], elevator["declined"], elevator["agents"]) == (False, True, ["rules", "search"])
    assert (walls["answer"], walls["routed_right"], walls["faithful"]) == ("error: 429 quota", False, False)
    metrics = agent_metrics(results)
    assert {k: metrics[k] for k in ("routing_accuracy", "exact_match", "answered_rate", "citation_precision", "declined_rate",
                                    "invalid_citation_rate", "faithfulness", "agent_calls")} == pytest.approx(
        {"routing_accuracy": 1 / 3, "exact_match": 1.0, "answered_rate": 0.0, "citation_precision": 0.5,
         "declined_rate": 1.0, "invalid_citation_rate": 1 / 3, "faithfulness": 1 / 3, "agent_calls": 1.0})
    assert metrics["latency_p95_s"] >= metrics["latency_p50_s"] >= 0
