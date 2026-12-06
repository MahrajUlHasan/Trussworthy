import re
import sqlite3
import zlib
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest

from trussworthy.ingest import SCHEMA
from trussworthy.train import EXPERIMENT, prepare


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep MLflow's database and artifacts out of the repo
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)


class FakeEmbedder:
    """Bag-of-words hashing: texts that share words get similar vectors. Same interface as fastembed, no model download."""

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(64)
        for word in re.findall(r"[a-z]+", text.lower()):
            v[zlib.crc32(word.encode()) % 64] += 1
        return v / (np.linalg.norm(v) or 1)

    def passage_embed(self, texts):
        return [self._vector(t) for t in texts]

    def query_embed(self, text):
        return [self._vector(text)]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


class FakeSparse:
    """Keyword vectors like fastembed's BM25: one index per distinct word, so only shared words match."""

    def _vector(self, text: str) -> SimpleNamespace:
        indices = sorted({zlib.crc32(w.encode()) % 10_000 for w in _words(text)})
        return SimpleNamespace(indices=np.array(indices), values=np.ones(len(indices)))

    def passage_embed(self, texts):
        return [self._vector(t) for t in texts]

    def query_embed(self, text):
        return [self._vector(text)]


class FakeReranker:
    """Scores a card by how many of the question's words it contains, like fastembed's TextCrossEncoder.rerank."""

    def rerank(self, query, documents):
        return [float(len(_words(query) & _words(d))) for d in documents]


@pytest.fixture
def fake_sparse() -> FakeSparse:
    return FakeSparse()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


def element_row(**fields) -> dict:
    """One `elements` table row with harmless defaults."""
    row = dict.fromkeys(["name", "type_name", "predefined_type", "storey", "storey_elevation_m", "materials", "length_m",
                         "width_m", "height_m", "z_min_m", "area_m2", "mesh_vertices", "overall_width_m", "lining_thickness_m"])
    row.update(model_id="A", ifc_class="IfcWall", psets="{}", n_openings=0, fills_opening=0, n_connections=0, n_parts=0,
               part_of_assembly=0)
    return {**row, **fields}


@pytest.fixture
def toy_elements() -> pd.DataFrame:
    """Five buildings of long concrete walls and short wooden doors, plus one wall-sized concrete proxy."""
    rows = []
    for b in range(5):  # five buildings, so every fold holds one out
        for i in range(7):
            rows.append(("IfcWallStandardCase", f"B{b}_x", "Wall", "Concrete", 4 + i, 0.2, 3.0))
            rows.append(("IfcDoor", f"B{b}_x", "Door", "Wood", 0.9, 0.1, 2.1))
    rows.append(("IfcBuildingElementProxy", "B0_x", "Thing", "Concrete", 5.0, 0.2, 3.0))
    df = pd.DataFrame(rows, columns=["ifc_class", "model_id", "name", "materials", "length_m", "width_m", "height_m"])
    return prepare(df.assign(type_name=None, storey_elevation_m=0.0, z_min_m=0.0, area_m2=None, mesh_vertices=None,
                             n_openings=0, fills_opening=0, n_connections=0, n_parts=0, part_of_assembly=0))


RULE_ROWS = [
    element_row(global_id="d1", ifc_class="IfcDoor", name="Narrow door", storey="L1", overall_width_m=0.9, lining_thickness_m=0.05),
    element_row(global_id="d2", ifc_class="IfcDoor", name="Wide door", storey="L1", overall_width_m=1.2, lining_thickness_m=0.05),
    element_row(global_id="d3", ifc_class="IfcDoor", name="Old door", storey="L1", overall_width_m=0.85),
    element_row(global_id="w1", ifc_class="IfcWallStandardCase", storey="L1", psets='{"Pset_WallCommon": {"FireRating": "EI60"}}'),
    element_row(global_id="w2", ifc_class="IfcWall", storey="L1", psets='{"Pset_WallCommon": {"IsExternal": true}}'),
    element_row(global_id="w3", ifc_class="IfcWall", storey="L1"),
    element_row(global_id="p1", ifc_class="IfcBuildingElementProxy", name="Box"),
    element_row(global_id="x1", model_id="B", ifc_class="IfcDoor", storey="L1", overall_width_m=0.5),
]


@pytest.fixture
def rules_db(tmp_path):
    """An elements database file: model A fails every rule once or twice; model B has one narrow door."""
    path = tmp_path / "elements.db"
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    con.executemany(f"INSERT INTO elements ({', '.join(RULE_ROWS[0])}) VALUES ({', '.join(':' + c for c in RULE_ROWS[0])})",
                    RULE_ROWS)
    con.commit()
    con.close()
    return path
