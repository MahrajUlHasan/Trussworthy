"""Train IFC class classifiers on the ingested elements, cross-validated by building, and log every run to MLflow."""

import argparse
import sqlite3
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trussworthy.mlp import TorchMLP

EXPERIMENT = "element-classifier"
PROXY = "IfcBuildingElementProxy"
OTHER = "Other"  # every labelled class too rare to learn on its own, so the model can say "none of the known classes"
MIN_SAMPLES = 30  # rarer classes can't be learned or scored reliably
MIN_BUILDINGS = 2  # a class seen in one building can never be scored on a held-out building
TARGET_ACCURACY = 0.85  # only suggest a class when suggestions that confident were right this often
THRESHOLDS = [*np.arange(0.30, 1.0, 0.05).round(2).tolist(), 0.99, 0.999]
MIN_EVIDENCE = 10  # held-out predictions a class needs above a threshold before its accuracy there is trusted
NUMERIC = [
    "length_m", "width_m", "height_m", "z_above_storey_m", "width_ratio", "height_ratio", "area_m2", "mesh_vertices",
    "n_openings", "fills_opening", "n_connections", "n_parts", "part_of_assembly",
]


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived model inputs. Needs only element columns, so the API can use it on elements without a label."""
    df = df.copy()
    # shortcut: z_min is in world coordinates and storey elevation is relative to the building; fine while buildings sit near z = 0.
    df["z_above_storey_m"] = df["z_min_m"] - df["storey_elevation_m"]
    length = df["length_m"].where(df["length_m"] > 0)  # avoid dividing by zero
    df["width_ratio"] = df["width_m"] / length  # ~0.04 for walls, ~1 for columns
    df["height_ratio"] = df["height_m"] / length  # >1 for columns, <0.1 for beams and slabs
    df["materials"] = df["materials"].fillna("")
    df["names"] = df["name"].fillna("") + " " + df["type_name"].fillna("")
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = features(df)
    df["label"] = df["ifc_class"].str.replace(r"(StandardCase|ElementedCase)$", "", regex=True)
    # Discipline files of one building share a prefix (Clinic_*, Building-*), so they must land in the same fold.
    # This also groups the two KIT AC20-* buildings, which only makes the split stricter.
    df["building"] = df["model_id"].str.split(r"[_-]").str[0]
    return df


def load(db_path: Path) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM elements", con)
    con.close()
    return prepare(df)


def pipeline(model: str, use_names: bool):
    # Never feed the label in: no ifc_class, type class, predefined type or pset names (Pset_WallCommon gives the answer away).
    text = {"analyzer": "char_wb", "ngram_range": (3, 4), "min_df": 3}  # char n-grams cope with the models' many languages
    features = [
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUMERIC),
        ("materials", TfidfVectorizer(max_features=300, **text), "materials"),
    ]
    if use_names:
        features.append(("names", TfidfVectorizer(max_features=500, **text), "names"))
    classifier = {
        "logreg": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "hgb": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
        "mlp": TorchMLP(),
    }[model]
    return make_pipeline(ColumnTransformer(features, sparse_threshold=0), classifier)


def learnable(labelled: pd.DataFrame) -> pd.Index:
    stats = labelled.groupby("label")["building"].agg(["size", "nunique"])
    return stats[(stats["size"] >= MIN_SAMPLES) & (stats["nunique"] >= MIN_BUILDINGS)].index


def with_targets(labelled: pd.DataFrame) -> pd.DataFrame:
    """Keep learnable classes, fold the rest into OTHER, and drop OTHER too if it is still not learnable."""
    labelled = labelled.assign(label=labelled["label"].where(labelled["label"].isin(learnable(labelled)), OTHER))
    return labelled[labelled["label"].isin(learnable(labelled))]


def class_thresholds(pred: np.ndarray, confidence: np.ndarray, right: np.ndarray) -> dict[str, float]:
    """Per predicted class, the lowest confidence at which held-out predictions were right TARGET_ACCURACY of the time.

    Classes that never get there are left out and never suggested. One global threshold doesn't work: the model is
    overconfident on unseen buildings, and how much differs a lot by class (a "column" at 0.999 was right 20% of the time).
    """
    found = {}
    for cls in np.unique(pred):
        for t in THRESHOLDS:
            hit = (pred == cls) & (confidence >= t)
            if hit.sum() >= MIN_EVIDENCE and right[hit].mean() >= TARGET_ACCURACY:
                found[str(cls)] = t
                break
    return found


def is_sure(pred: np.ndarray, confidence: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    return confidence >= np.array([thresholds.get(p, np.inf) for p in pred])


def suggest(model, thresholds: dict[str, float], elements: pd.DataFrame) -> list[dict]:
    """Most likely class of each element, its confidence, and whether that is sure enough to suggest to a person."""
    probs = model.predict_proba(features(elements))
    labels, confidence = model.classes_[probs.argmax(axis=1)], probs.max(axis=1)
    sure = is_sure(labels, confidence, thresholds)
    return [{"label": str(lb), "confidence": float(c), "sure": bool(s)} for lb, c, s in zip(labels, confidence, sure)]


def run(df: pd.DataFrame, model: str, use_names: bool) -> dict:
    """Cross-validate one setup, refit it on all labelled elements, and log both to MLflow."""
    labelled = with_targets(df[df["label"] != PROXY])
    folds = GroupKFold(n_splits=min(5, labelled["building"].nunique()))
    with mlflow.start_run(run_name=f"{model}{'+names' if use_names else ''}"):
        mlflow.log_params({"model": model, "use_names": use_names, "min_samples": MIN_SAMPLES, "min_buildings": MIN_BUILDINGS,
                           "folds": folds.n_splits,
                           "classes": labelled["label"].nunique(), "train_rows": len(labelled)})
        y, groups = labelled["label"], labelled["building"]
        probs = cross_val_predict(pipeline(model, use_names), labelled, y, groups=groups, cv=folds, method="predict_proba")
        pred = np.unique(y)[probs.argmax(axis=1)]  # probability columns follow the sorted class names
        confidence = probs.max(axis=1)
        right = pred == y.to_numpy()
        thresholds = class_thresholds(pred, confidence, right)
        sure = is_sure(pred, confidence, thresholds)
        fold_f1 = [f1_score(y.iloc[test], pred[test], average="macro") for _, test in folds.split(labelled, y, groups)]
        known = sorted(set(y) - {OTHER})
        metrics = {
            "macro_f1": f1_score(y, pred, average="macro"),
            "macro_f1_known": f1_score(y, pred, labels=known, average="macro"),  # comparable with runs before OTHER existed
            "macro_f1_fold_std": float(np.std(fold_f1)),  # how much the score moves between folds
            "accuracy": accuracy_score(y, pred),
            "confident_classes": len(thresholds),
            "confident_coverage": float(sure.mean()),  # share of elements that get a suggestion
            "confident_accuracy": float(right[sure].mean()) if sure.any() else 0.0,
        }
        mlflow.log_metrics(metrics)
        mlflow.log_dict(thresholds, "class_thresholds.json")
        mlflow.log_text(classification_report(y, pred, zero_division=0), "classification_report.txt")

        fitted = pipeline(model, use_names).fit(labelled, y)
        # skops (MLflow's safe format) only loads listed types. These are safe because we only load models we trained ourselves.
        trusted = ["numpy.dtype", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor", "trussworthy.mlp.TorchMLP"]
        mlflow.sklearn.log_model(fitted, name="model", input_example=labelled.head(3), skops_trusted_types=trusted)
        proxies = df[df["label"] == PROXY]
        proxy_probs = fitted.predict_proba(proxies) if len(proxies) else np.empty((0, len(fitted.classes_)))
        proxy_pred = fitted.classes_[proxy_probs.argmax(axis=1)]
        proxy_sure = is_sure(proxy_pred, proxy_probs.max(axis=1), thresholds)
        guesses = pd.Series(proxy_pred[proxy_sure], dtype=str).value_counts()
        mlflow.log_text(f"{(~proxy_sure).sum()} unsure\n{guesses.to_string()}", "proxy_predictions.txt")
    return {**metrics, "thresholds": thresholds, "proxy_guesses": guesses.head(5).to_dict(), "proxies_unsure": int((~proxy_sure).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/elements.db"))
    args = parser.parse_args()
    df = load(args.db)
    mlflow.set_experiment(EXPERIMENT)
    for model in ("logreg", "hgb", "mlp"):
        for use_names in (False, True):
            r = run(df, model, use_names)
            print(f"{model:6} names={use_names!s:5}  macro-F1 {r['macro_f1']:.3f} ± {r['macro_f1_fold_std']:.3f}"
                  f" (known classes {r['macro_f1_known']:.3f})"
                  f"  accuracy {r['accuracy']:.3f}  confident: {r['confident_coverage']:.0%} covered,"
                  f" {r['confident_accuracy']:.0%} right ({r['confident_classes']} classes)"
                  f"  proxies -> {r['proxy_guesses']}, {r['proxies_unsure']} unsure")


if __name__ == "__main__":
    main()
