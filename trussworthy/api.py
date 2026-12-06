"""HTTP API that classifies IFC elements with a trained model and answers questions about a building model.

Run from the repo root (where mlflow.db and data/qdrant live): uvicorn trussworthy.api:create_app --factory
"""

import os
from functools import cache, partial
from typing import Annotated

import mlflow
import pandas as pd
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from trussworthy.ask import ask, gemini
from trussworthy.retrieval import EMBEDDING_MODEL, RERANK_MODEL, SPARSE_MODEL, retrieve
from trussworthy.train import EXPERIMENT, features, is_sure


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
        probs = model.predict_proba(features(pd.DataFrame([e.model_dump() for e in elements])))
        labels, confidence = model.classes_[probs.argmax(axis=1)], probs.max(axis=1)
        sure = is_sure(labels, confidence, thresholds)
        return [Prediction(label=str(lb), confidence=float(c), sure=bool(s)) for lb, c, s in zip(labels, confidence, sure)]

    @app.post("/ask")
    def answer(q: Question, search: Annotated[object, Depends(search_pipeline)],
               llm: Annotated[object, Depends(answer_model)]) -> Answer:
        return Answer(**ask(q.question, q.model_id, search, llm))

    return app
