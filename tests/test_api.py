from fastapi.testclient import TestClient
from test_agents import scripted

from trussworthy.api import agent_model, answer_model, create_app, database, search_pipeline
from trussworthy.retrieval import ABSTAIN_BELOW
from trussworthy.train import run


def test_classify(toy_elements, mlflow_tmp):
    run(toy_elements, "mlp", use_names=False)  # also proves the PyTorch model survives saving and loading
    client = TestClient(create_app())  # picks the best (only) run

    assert client.get("/health").json()["classes"] == ["IfcDoor", "IfcWall"]
    wall = {"materials": "Concrete", "length_m": 6, "width_m": 0.2, "height_m": 3, "z_min_m": 0, "storey_elevation_m": 0}
    door = {"materials": "Wood", "length_m": 0.9, "width_m": 0.1, "height_m": 2.1, "z_min_m": 0, "storey_elevation_m": 0}
    got = client.post("/classify", json=[wall, door]).json()
    assert [(p["label"], p["sure"]) for p in got] == [("IfcWall", True), ("IfcDoor", True)]
    assert all(0.5 < p["confidence"] <= 1 for p in got)
    assert client.post("/classify", json=[]).json() == []


def test_ask(toy_elements, mlflow_tmp):
    run(toy_elements, "logreg", use_names=False)
    app = create_app()
    door = {"model_id": "A", "global_id": "a1", "ifc_class": "IfcDoor", "storey": "Level 1", "text": "door", "score": ABSTAIN_BELOW + 1}
    app.dependency_overrides[search_pipeline] = lambda: lambda question, model_id: [door]  # no index or models needed
    app.dependency_overrides[answer_model] = lambda: lambda system, user: "The door [E:a1]."
    client = TestClient(app)

    got = client.post("/ask", json={"question": "Where is the door?", "model_id": "A"}).json()
    assert got == {"answer": "The door [E:a1].", "abstained": False, "invalid_citations": [],
                   "citations": [{"global_id": "a1", "ifc_class": "IfcDoor", "storey": "Level 1", "text": "door"}]}
    assert client.post("/ask", json={"question": "", "model_id": "A"}).status_code == 422


def test_chat_and_fix_approval(toy_elements, mlflow_tmp, rules_db):
    run(toy_elements, "logreg", use_names=False)  # the real classifier runs on the proxy
    app = create_app()
    llm, _ = scripted([{"agent": "rules", "task": "check the rules"},
                       {"agent": "finish", "task": "done", "answer": "Four rules fail [R:door-width]; fixes wait for approval."}])
    app.dependency_overrides.update({database: lambda: rules_db, agent_model: lambda: llm, search_pipeline: lambda: None})
    client = TestClient(app)

    got = client.post("/chat", json={"question": "What should we fix?", "model_id": "A"}).json()
    assert got["answer"] == "Four rules fail [R:door-width]; fixes wait for approval."
    assert [s["agent"] for s in got["steps"]] == ["rules"]
    pending = client.get("/proposals", params={"model_id": "A", "status": "pending"}).json()
    assert sorted(p["rule_id"] for p in pending) == ["door-width", "no-storey", "proxy", "wall-fire-rating"]

    first = pending[0]["id"]
    approved = client.post(f"/proposals/{first}", json={"status": "approved", "note": "ok"}).json()
    assert (approved["status"], approved["note"]) == ("approved", "ok") and approved["decided_at"]
    assert client.post(f"/proposals/{first}", json={"status": "rejected"}).status_code == 409  # decisions are final
    assert client.post("/proposals/999", json={"status": "approved"}).status_code == 404
    assert client.post(f"/proposals/{first}", json={"status": "maybe"}).status_code == 422
    assert [p["id"] for p in client.get("/proposals", params={"model_id": "A", "status": "approved"}).json()] == [first]
