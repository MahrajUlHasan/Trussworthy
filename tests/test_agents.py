import json
import sqlite3

import pytest

from trussworthy import agents, rules
from trussworthy.agents import SQL_SYSTEM, SUPERVISOR, build_graph, chat, run_sql
from trussworthy.retrieval import ABSTAIN_BELOW


def test_rule_checks(rules_db):
    con = rules.open_db(rules_db)
    failing = {rule: {r["global_id"]: r["finding"] for r in rows} for rule, rows in rules.check(con, "A").items()}
    assert failing == {
        "door-width": {"d1": "clear width 0.80 m", "d3": "clear width 0.85 m (estimate: no lining data)"},
        "wall-fire-rating": {"w2": "Pset_WallCommon has no FireRating", "w3": "no Pset_WallCommon"},
        "no-storey": {"p1": "not in any storey"},
        "proxy": {"p1": "generic proxy element"},
    }
    assert [r["global_id"] for r in rules.check(con, "A", door_min_width_m=0.82)["door-width"]] == ["d1"]


def test_fixes_wait_for_a_decision(rules_db):
    con = rules.open_db(rules_db)
    prompts = []

    def llm(system, user):
        prompts.append(user)
        return "Widen [E:d1] and [E:d3], see [R:door-width]; also [E:zz]."

    failures = rules.check(con, "A")
    door = next(p for p in rules.propose(con, "A", failures, llm) if p["rule_id"] == "door-width")
    assert len(prompts) == 4  # one draft per failing rule
    assert '<card id="E:d1">' in prompts[0] and "Finding: clear width 0.80 m." in prompts[0]
    assert (door["status"], door["global_ids"]) == ("pending", ["d1", "d3"])
    assert door["fix"] == "Widen [E:d1] and [E:d3], see [R:door-width]; also ."  # ids it wasn't shown are removed

    rules.propose(con, "A", failures, llm)
    assert len(prompts) == 4  # pending proposals are not drafted again
    assert rules.decide(con, door["id"], "rejected", "too vague")["note"] == "too vague"
    with pytest.raises(ValueError, match="already rejected"):
        rules.decide(con, door["id"], "approved")
    assert rules.decide(con, 999, "approved") is None
    rules.propose(con, "A", failures, llm)
    assert len(prompts) == 5  # a rejected fix gets a new draft
    assert [p["status"] for p in rules.proposals(con, "A") if p["rule_id"] == "door-width"] == ["pending", "rejected"]


def test_sql_is_read_only_and_sees_one_model(rules_db, tmp_path, monkeypatch):
    assert run_sql(rules_db, "A", "SELECT count(*) FROM elements") == {"columns": ["count(*)"], "rows": [[7]], "row_count": 1,
                                                                      "truncated": False}
    monkeypatch.setattr(agents, "MAX_ROWS", 2)
    assert run_sql(rules_db, "A", "SELECT global_id FROM elements") == {"columns": ["global_id"], "rows": [["d1"], ["d2"]],
                                                                       "row_count": 7, "truncated": True}
    for bad in ("DELETE FROM elements", f"ATTACH DATABASE '{tmp_path / 'x.db'}' AS x", "SELECT 1; DROP TABLE elements",
                "PRAGMA table_info(elements)", "SELECT * FROM src.elements"):
        assert "error" in run_sql(rules_db, "A", bad), bad
    assert sqlite3.connect(rules_db).execute("SELECT count(*) FROM elements").fetchone() == (8,)
    assert not (tmp_path / "x.db").exists()
    monkeypatch.setattr(agents, "SQL_SECONDS", 0.1)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    assert run_sql(rules_db, "A", endless) == {"error": "interrupted"}


def scripted(routes, queries=("SELECT global_id FROM elements WHERE ifc_class = 'IfcDoor'",)):
    """A fake LLM: the supervisor follows `routes`, the SQL agent writes `queries` in turn, fix drafts are fixed text."""
    routes, queries, calls = list(routes), list(queries), []

    def llm(system, user, schema=None):
        calls.append((system, user, schema))
        if system == SUPERVISOR:
            return json.dumps(routes.pop(0))
        if system == SQL_SYSTEM:
            return json.dumps({"sql": queries.pop(0)})
        return "Reclassify [E:p1] [R:proxy]."

    return llm, calls


def test_supervisor_calls_each_agent_then_answers(rules_db):
    llm, calls = scripted([
        {"agent": "sql", "task": "list the doors"},
        {"agent": "search", "task": "wooden doors"},
        {"agent": "classifier", "task": "classify the proxies"},
        {"agent": "rules", "task": "check the rules"},
        {"agent": "finish", "task": "done", "answer": "Doors [E:d1] [E:d2], a box [E:p1] [R:proxy], made up [E:zz] [R:nope]."},
    ])
    hit = {"global_id": "d2", "text": "door", "score": ABSTAIN_BELOW + 1}
    classify = lambda rows: [{"label": "IfcColumn", "confidence": 0.9, "sure": True} for _ in rows]
    got = chat(build_graph(rules_db, lambda text, model_id: [hit], classify, llm), "What is in this model?", "A")

    assert [s["agent"] for s in got["steps"]] == ["sql", "search", "classifier", "rules"]
    sql, search, classifier, checks = (s["result"] for s in got["steps"])
    assert sql["rows"] == [["d1"], ["d2"], ["d3"]]
    assert search == {"elements": [{"global_id": "d2", "card": "door"}]}
    assert (classifier["classified"], classifier["sure"]) == (1, {"IfcColumn": 1})
    proxy = next(r for r in checks if r["rule_id"] == "proxy")
    assert proxy["examples"][0]["finding"] == "generic proxy element; classifier suggests IfcColumn (sure, 0.90)"
    assert (proxy["proposal"]["status"], proxy["proposal"]["fix"]) == ("pending", "Reclassify [E:p1] [R:proxy].")
    assert got["answer"] == "Doors [E:d1] [E:d2], a box [E:p1] [R:proxy], made up  ."
    assert got["invalid_citations"] == ["E:zz", "R:nope"]
    assert calls[-1][2]["properties"]["agent"]["enum"] == ["finish"]  # out of agent calls after MAX_STEPS
    assert "No agent calls are left" in calls[-1][1]


def test_sql_agent_retries_with_the_error(rules_db):
    llm, calls = scripted([{"agent": "sql", "task": "count walls"}, {"agent": "sql", "task": "count walls again"},
                           {"agent": "finish", "task": "done", "answer": "3 walls."}],
                          queries=["SELEC nonsense", "SELECT count(*) FROM elements WHERE ifc_class LIKE 'IfcWall%'"])
    got = chat(build_graph(rules_db, None, None, llm), "How many walls?", "A")
    assert "error" in got["steps"][0]["result"] and got["steps"][1]["result"]["rows"] == [[3]]
    second_sql_prompt = [user for system, user, _ in calls if system == SQL_SYSTEM][1]
    assert "Earlier query: SELEC nonsense" in second_sql_prompt and "It failed with" in second_sql_prompt


def test_ids_anywhere_in_a_result_are_citable(rules_db):
    llm, _ = scripted([{"agent": "sql", "task": "list walls"}, {"agent": "finish", "task": "done", "answer": "[E:w2] [E:w3] [E:w]."}],
                      queries=["SELECT count(*) AS n, group_concat(global_id) AS ids FROM elements WHERE ifc_class LIKE 'IfcWall%'"])
    got = chat(build_graph(rules_db, None, None, llm), "Which walls are there?", "A")
    assert got["steps"][0]["result"]["rows"] == [[3, "w1,w2,w3"]]
    assert (got["answer"], got["invalid_citations"]) == ("[E:w2] [E:w3] .", ["E:w"])  # "w" is only part of an id


def test_search_gate_and_missing_answer(rules_db):
    llm, _ = scripted([{"agent": "search", "task": "elevator"}, {"agent": "finish", "task": "nothing found"}])
    weak = {"global_id": "d2", "text": "door", "score": ABSTAIN_BELOW - 1}
    got = chat(build_graph(rules_db, lambda text, model_id: [weak], None, llm), "Where is the elevator?", "A")
    assert got["steps"][0]["result"]["elements"] == [] and got["answer"] == agents.NO_ANSWER
