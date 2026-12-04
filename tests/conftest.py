import mlflow
import pandas as pd
import pytest

from trussworthy.train import EXPERIMENT, prepare


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep MLflow's database and artifacts out of the repo
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)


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
