"""HTTP API that classifies IFC elements with a trained model.

Run from the repo root (where mlflow.db lives): uvicorn trussworthy.api:create_app --factory
"""

import os

import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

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

    return app
