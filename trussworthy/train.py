"""Train IFC class classifiers on the ingested elements, cross-validated by building, and log every run to MLflow."""

import argparse
import sqlite3
from pathlib import Path

import mlflow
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

PROXY = "IfcBuildingElementProxy"
MIN_SAMPLES = 30  # rarer classes can't be learned or scored reliably
MIN_BUILDINGS = 2  # a class seen in one building can never be scored on a held-out building
SIZE = ["length_m", "width_m", "height_m", "z_above_storey_m"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["ifc_class"].str.replace(r"(StandardCase|ElementedCase)$", "", regex=True)
    # Discipline files of one building share a prefix (Clinic_*, Building-*), so they must land in the same fold.
    # This also groups the two KIT AC20-* buildings, which only makes the split stricter.
    df["building"] = df["model_id"].str.split(r"[_-]").str[0]
    # shortcut: z_min is in world coordinates and storey elevation is relative to the building; fine while buildings sit near z = 0.
    df["z_above_storey_m"] = df["z_min_m"] - df["storey_elevation_m"]
    df["materials"] = df["materials"].fillna("")
    df["names"] = df["name"].fillna("") + " " + df["type_name"].fillna("")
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
        ("size", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), SIZE),
        ("materials", TfidfVectorizer(max_features=300, **text), "materials"),
    ]
    if use_names:
        features.append(("names", TfidfVectorizer(max_features=500, **text), "names"))
    classifier = {
        "logreg": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "hgb": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
    }[model]
    return make_pipeline(ColumnTransformer(features, sparse_threshold=0), classifier)


def run(df: pd.DataFrame, model: str, use_names: bool) -> dict:
    """Cross-validate one setup, refit it on all labelled elements, and log both to MLflow."""
    labelled = df[df["label"] != PROXY]
    stats = labelled.groupby("label")["building"].agg(["size", "nunique"])
    labelled = labelled[labelled["label"].isin(stats[(stats["size"] >= MIN_SAMPLES) & (stats["nunique"] >= MIN_BUILDINGS)].index)]
    folds = GroupKFold(n_splits=min(5, labelled["building"].nunique()))
    with mlflow.start_run(run_name=f"{model}{'+names' if use_names else ''}"):
        mlflow.log_params({"model": model, "use_names": use_names, "min_samples": MIN_SAMPLES, "min_buildings": MIN_BUILDINGS,
                           "folds": folds.n_splits,
                           "classes": labelled["label"].nunique(), "train_rows": len(labelled)})
        pred = cross_val_predict(pipeline(model, use_names), labelled, labelled["label"], groups=labelled["building"], cv=folds)
        metrics = {"macro_f1": f1_score(labelled["label"], pred, average="macro"),
                   "accuracy": accuracy_score(labelled["label"], pred)}
        mlflow.log_metrics(metrics)
        mlflow.log_text(classification_report(labelled["label"], pred, zero_division=0), "classification_report.txt")

        fitted = pipeline(model, use_names).fit(labelled, labelled["label"])
        # skops (MLflow's safe format) only loads listed types. These are safe because we only load models we trained ourselves.
        trusted = ["numpy.dtype", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]
        mlflow.sklearn.log_model(fitted, name="model", input_example=labelled.head(3), skops_trusted_types=trusted)
        proxies = df[df["label"] == PROXY]
        guesses = pd.Series(fitted.predict(proxies) if len(proxies) else [], dtype=str).value_counts()
        mlflow.log_text(guesses.to_string(), "proxy_predictions.txt")
    return {**metrics, "proxy_guesses": guesses.head(5).to_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/elements.db"))
    args = parser.parse_args()
    df = load(args.db)
    mlflow.set_experiment("element-classifier")
    for model in ("logreg", "hgb"):
        for use_names in (False, True):
            r = run(df, model, use_names)
            print(f"{model:6} names={use_names!s:5}  macro-F1 {r['macro_f1']:.3f}  accuracy {r['accuracy']:.3f}  proxies -> {r['proxy_guesses']}")


if __name__ == "__main__":
    main()
