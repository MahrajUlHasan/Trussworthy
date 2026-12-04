import mlflow
import pandas as pd

from trussworthy.train import prepare, run


def test_run_learns_walls_from_doors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep MLflow's database and artifacts out of the repo
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    rows = []
    for b in range(5):  # five buildings, so every fold holds one out
        for i in range(7):
            rows.append(("IfcWallStandardCase", f"B{b}_x", "Wall", "Concrete", 4 + i, 0.2, 3.0))
            rows.append(("IfcDoor", f"B{b}_x", "Door", "Wood", 0.9, 0.1, 2.1))
    rows.append(("IfcBuildingElementProxy", "B0_x", "Thing", "Concrete", 5.0, 0.2, 3.0))
    df = pd.DataFrame(rows, columns=["ifc_class", "model_id", "name", "materials", "length_m", "width_m", "height_m"])
    df = prepare(df.assign(type_name=None, storey_elevation_m=0.0, z_min_m=0.0))

    assert set(df["label"]) == {"IfcWall", "IfcDoor", "IfcBuildingElementProxy"}  # StandardCase folded into its base class
    assert df["building"].nunique() == 5

    result = run(df, "logreg", use_names=False)
    assert result["macro_f1"] == 1.0
    assert result["proxy_guesses"] == {"IfcWall": 1}  # wall-sized concrete proxy
