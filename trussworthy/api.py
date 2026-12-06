"""HTTP API that classifies IFC elements, answers questions about a building model, and records decisions on fixes.

Run from the repo root (where mlflow.db, data/elements.db and data/qdrant live): uvicorn trussworthy.api:create_app --factory
"""

import os
from contextlib import closing
from functools import cache, partial
from pathlib import Path
from typing import Annotated, Literal

import mlflow
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from trussworthy import rules
from trussworthy.agents import build_graph, chat
from trussworthy.ask import ask, gemini
from trussworthy.retrieval import EMBEDDING_MODEL, RERANK_MODEL, SPARSE_MODEL, retrieve
from trussworthy.train import EXPERIMENT, suggest


class Element(BaseModel):
    """One element as stored in the `elements` table; missing values are allowed."""

    name: str | None = None
    type_name: str | None = None
    materials: str | None = None
    storey_elevation_m: float | None = None
    length_m: float | None = None
    width_m: float | None = None
    height_m: float | None = None
    z_min_m: float | None = None
    area_m2: float | None = None
    mesh_vertices: int | None = None
    n_openings: int = 0
    fills_opening: int = 0
    n_connections: int = 0
    n_parts: int = 0
    part_of_assembly: int = 0


class Prediction(BaseModel):
    label: str  # most likely class; "Other" means none of the known classes
    confidence: float
    sure: bool  # confident enough, by this class's held-out threshold, to suggest to a user


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)  # also caps what one request can cost in LLM tokens
    model_id: str  # file name of the ingested IFC model, e.g. "Duplex_A_20110907"


class Citation(BaseModel):
    global_id: str
    ifc_class: str
    storey: str | None
    text: str  # the element card the answer was based on


class Answer(BaseModel):
    answer: str
    abstained: bool  # true when the best evidence was too weak to answer
    citations: list[Citation]
    invalid_citations: list[str]  # ids the LLM cited that were not among the retrieved cards; removed from the answer


class Step(BaseModel):
    agent: str  # sql, search, classifier or rules
    task: str  # what the supervisor asked it to do
    result: dict | list  # what it returned to the supervisor


class ChatAnswer(BaseModel):
    answer: str
    invalid_citations: list[str]  # cited ids (E:… or R:…) that no agent returned; removed from the answer
    steps: list[Step]


class Proposal(BaseModel):
    id: int
    model_id: str
    rule_id: str
    global_ids: list[str]  # the failing elements the fix covers
    fix: str
    status: Literal["pending", "approved", "rejected"]
    note: str | None
    created_at: str
    decided_at: str | None


class Decision(BaseModel):
    status: Literal["approved", "rejected"]
    note: str | None = Field(default=None, max_length=1000)


@cache
def search_pipeline():
    """The search index and models, loaded on the first /ask: about 2 GB of memory and several seconds."""
    from fastembed import SparseTextEmbedding, TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    from qdrant_client import QdrantClient

    # Requests run on a thread pool; the local index is only read here, so sharing it across threads is safe.
    client = QdrantClient(path="data/qdrant", force_disable_check_same_thread=True)
    return partial(retrieve, client, TextEmbedding(EMBEDDING_MODEL), SparseTextEmbedding(SPARSE_MODEL),
                   TextCrossEncoder(RERANK_MODEL))


def answer_model():
    return gemini


def agent_model():
    # Low thinking: routing and SQL calls took 2-4x less time with the same decisions on the smoke questions.
    return partial(gemini, thinking="low")


def database() -> Path:
    return Path("data/elements.db")


def best_run_id() -> str:
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], filter_string="attributes.status = 'FINISHED'",
                              order_by=["metrics.macro_f1_known DESC"], max_results=1)
    if runs.empty:
        raise RuntimeError(f"No finished run in MLflow experiment {EXPERIMENT!r}; run python -m trussworthy.train first")
    return runs.loc[0, "run_id"]


def create_app(run_id: str | None = None) -> FastAPI:
    """Serve the given run, else MODEL_RUN_ID, else the finished run with the best known-class macro-F1."""
    run_id = run_id or os.environ.get("MODEL_RUN_ID") or best_run_id()
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    thresholds = mlflow.artifacts.load_dict(f"runs:/{run_id}/class_thresholds.json")
    # MLflow sets up OpenTelemetry in this process, which switches on FastAPI's own telemetry; that crashes against the
    # installed OpenTelemetry version, and we don't use it.
    app = FastAPI(title="Trussworthy", telemetry={"tracing": False, "metrics": False, "logs": False})

    @app.get("/health")
    def health() -> dict:
        return {"run_id": run_id, "classes": model.classes_.tolist()}

    @app.post("/classify")
    def classify(elements: list[Element]) -> list[Prediction]:
        if not elements:
            return []
        return [Prediction(**p) for p in suggest(model, thresholds, pd.DataFrame([e.model_dump() for e in elements]))]

    @app.post("/ask")
    def answer(q: Question, search: Annotated[object, Depends(search_pipeline)],
               llm: Annotated[object, Depends(answer_model)]) -> Answer:
        return Answer(**ask(q.question, q.model_id, search, llm))

    @app.post("/chat")
    def agent_chat(q: Question, search: Annotated[object, Depends(search_pipeline)],
                   llm: Annotated[object, Depends(agent_model)], db: Annotated[Path, Depends(database)]) -> ChatAnswer:
        """Answer with the agents; rule fixes they draft show up under /proposals."""
        graph = build_graph(db, search, lambda rows: suggest(model, thresholds, pd.DataFrame(rows)), llm)
        return ChatAnswer(**chat(graph, q.question, q.model_id))

    @app.get("/proposals")
    def list_proposals(model_id: str, db: Annotated[Path, Depends(database)],
                       status: Literal["pending", "approved", "rejected"] | None = None) -> list[Proposal]:
        """Fix proposals for a model, newest first. status=approved is the issue list to export."""
        with closing(rules.open_db(db)) as con:
            return [Proposal(**p) for p in rules.proposals(con, model_id, status)]

    @app.post("/proposals/{proposal_id}")
    def decide(proposal_id: int, decision: Decision, db: Annotated[Path, Depends(database)]) -> Proposal:
        with closing(rules.open_db(db)) as con:
            try:
                proposal = rules.decide(con, proposal_id, decision.status, decision.note)
            except ValueError as e:
                raise HTTPException(409, str(e)) from e
        if proposal is None:
            raise HTTPException(404, f"no proposal {proposal_id}")
        return Proposal(**proposal)

    return app
