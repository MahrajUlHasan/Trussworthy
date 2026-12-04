import mlflow
import numpy as np
import pandas as pd

from trussworthy.train import OTHER, class_thresholds, is_sure, prepare, run, with_targets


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
    df = prepare(df.assign(type_name=None, storey_elevation_m=0.0, z_min_m=0.0, area_m2=None, mesh_vertices=None,
                           n_openings=0, fills_opening=0, n_connections=0, n_parts=0, part_of_assembly=0))

    assert set(df["label"]) == {"IfcWall", "IfcDoor", "IfcBuildingElementProxy"}  # StandardCase folded into its base class
    assert df["building"].nunique() == 5
    assert df["height_ratio"].iloc[0] == 3.0 / 4  # height over footprint length

    result = run(df, "logreg", use_names=False)
    assert result["macro_f1"] == 1.0
    assert result["macro_f1_fold_std"] == 0.0
    # Every out-of-fold guess is right, so both classes pass at the lowest threshold and every element gets a suggestion.
    assert result["thresholds"] == {"IfcDoor": 0.3, "IfcWall": 0.3}
    assert (result["confident_coverage"], result["confident_accuracy"]) == (1.0, 1.0)
    assert (result["proxy_guesses"], result["proxies_unsure"]) == ({"IfcWall": 1}, 0)  # wall-sized concrete proxy


def test_rare_classes_fold_into_other():
    def rows(label, n, buildings):
        return [(label, f"B{i % buildings}") for i in range(n)]

    df = pd.DataFrame(rows("IfcWall", 40, 2) + rows("IfcRamp", 15, 2) + rows("IfcChimney", 15, 2) + rows("IfcPlate", 40, 1),
                      columns=["label", "building"])
    # Ramp and chimney are too rare and the plate sits in one building, so all three become OTHER (70 rows, 2 buildings).
    assert with_targets(df)["label"].value_counts().to_dict() == {OTHER: 70, "IfcWall": 40}
    # With only one small rare class, OTHER itself is too small and is dropped.
    assert set(with_targets(df[df["label"].isin(["IfcWall", "IfcRamp"])])["label"]) == {"IfcWall"}


def test_class_thresholds_are_per_class():
    pred = np.array(["A"] * 20 + ["B"] * 20 + ["C"] * 20)
    confidence = np.array([0.5] * 20 + [0.5] * 10 + [0.95] * 10 + [0.99] * 20)
    right = np.array([True] * 20 + [False] * 10 + [True] * 10 + [False] * 20)
    # A is always right. B is wrong at 0.5 and right at 0.95, so the first threshold above 0.5 works.
    # C is confidently wrong, so it is never suggested.
    thresholds = class_thresholds(pred, confidence, right)
    assert thresholds == {"A": 0.3, "B": 0.55}
    assert is_sure(pred, confidence, thresholds).tolist() == [True] * 20 + [False] * 10 + [True] * 10 + [False] * 20
