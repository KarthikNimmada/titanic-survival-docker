"""Train and evaluate the Titanic survival prediction pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_data import PASSENGERS_CSV_PATH, main as prepare_dataset

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "titanic_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

NUMERIC_FEATURES = ["Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked", "Title"]

TITLE_MAP = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "Countess": "Rare",
    "Capt": "Rare",
    "Col": "Rare",
    "Don": "Rare",
    "Dr": "Rare",
    "Major": "Rare",
    "Rev": "Rare",
    "Sir": "Rare",
    "Jonkheer": "Rare",
    "Dona": "Rare",
}
STANDARD_TITLES = {"Mr", "Mrs", "Miss", "Master", "Rare"}


def extract_title(name: str | float | None) -> str:
    """Extract and normalize passenger title from a full name string."""
    if not isinstance(name, str) or not name.strip():
        return "Unknown"
    match = re.search(r",\s*([^.]+)\.", name)
    if not match:
        return "Unknown"
    raw_title = match.group(1).strip()
    if raw_title.startswith("the "):
        raw_title = raw_title[4:].strip()
    mapped = TITLE_MAP.get(raw_title, raw_title)
    return mapped if mapped in STANDARD_TITLES else "Rare"


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic model features shared across training and inference."""
    out = pd.DataFrame(index=df.index)
    out["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    out["SibSp"] = pd.to_numeric(df["SibSp"], errors="coerce").fillna(0).astype(int)
    out["Parch"] = pd.to_numeric(df["Parch"], errors="coerce").fillna(0).astype(int)
    out["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)

    out["Pclass"] = df["Pclass"].astype(str)
    out["Sex"] = df["Sex"].astype(str).str.strip().str.lower()
    embarked = df["Embarked"].fillna("S").astype(str).str.strip().str.upper()
    out["Embarked"] = embarked.replace({"": "S"})
    if "Name" in df.columns:
        out["Title"] = df["Name"].apply(extract_title)
    else:
        out["Title"] = "Unknown"
    return out


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Create the scikit-learn preprocessing and classification pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=3,
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def train_and_save(
    passengers_csv: Path = PASSENGERS_CSV_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, float | int | list[str]]:
    """Train the survival classifier, evaluate via 5-fold CV, and persist artifacts."""
    if not passengers_csv.exists():
        prepare_dataset()

    df = pd.read_csv(passengers_csv)
    X = build_feature_frame(df)
    y = df["Survived"].astype(int)

    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=("accuracy", "roc_auc", "f1"),
    )

    pipeline.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metrics: dict[str, float | int | list[str]] = {
        "rows": int(len(df)),
        "survivors": int(y.sum()),
        "survival_rate": round(float(y.mean()), 4),
        "cv_folds": 5,
        "cv_accuracy_mean": round(float(np.mean(cv_results["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(cv_results["test_accuracy"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(cv_results["test_roc_auc"])), 4),
        "cv_f1_mean": round(float(np.mean(cv_results["test_f1"])), 4),
        "features": [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES],
        "model_type": "RandomForestClassifier",
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    results = train_and_save()
    print(json.dumps(results, indent=2))
