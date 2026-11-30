"""FastAPI service for Titanic dataset analytics and survival prediction."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from prepare_data import PASSENGERS_CSV_PATH, SUMMARY_CSV_PATH, assign_age_group, main as prepare_dataset
from schema import (
    AgeGroupStat,
    AnalyticsResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    PassengerInput,
    PredictionResult,
)
from train import METRICS_PATH, MODEL_PATH, build_feature_frame, train_and_save

AGE_GROUP_ORDER = [
    "0-10",
    "10-20",
    "20-30",
    "30-40",
    "40-50",
    "50-60",
    "60-70",
    "70-80",
    "80-90",
    "Age missing",
]


class AppState:
    """In-memory container for loaded model, metrics, and dataset tables."""

    model: Any = None
    metrics: dict[str, Any] = {}
    passengers_df: pd.DataFrame = pd.DataFrame()
    summary_df: pd.DataFrame = pd.DataFrame()


state = AppState()


def load_artifacts() -> None:
    """Ensure dataset and trained model exist, then load them into memory."""
    if not PASSENGERS_CSV_PATH.exists() or not SUMMARY_CSV_PATH.exists():
        prepare_dataset()
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_save()

    state.model = joblib.load(MODEL_PATH)
    state.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    state.passengers_df = pd.read_csv(PASSENGERS_CSV_PATH)
    state.summary_df = pd.read_csv(SUMMARY_CSV_PATH)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load artifacts when the FastAPI application starts."""
    load_artifacts()
    yield


app = FastAPI(
    title="Titanic Dataset Analytics & Survival Prediction API",
    description="Dockerized Python ML and analytics service built on the 891-passenger Titanic dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


def _group_survival_breakdown(df: pd.DataFrame, column: str) -> dict[str, dict[str, float | int]]:
    """Compute count, survivor count, and survival rate grouped by a column."""
    breakdown: dict[str, dict[str, float | int]] = {}
    for key, group in df.groupby(column):
        total = int(len(group))
        survived = int(group["Survived"].sum())
        breakdown[str(key)] = {
            "total": total,
            "survived": survived,
            "did_not_survive": total - survived,
            "survival_rate": round(survived / total, 4) if total else 0.0,
        }
    return breakdown


def _build_age_group_stats(df: pd.DataFrame) -> list[AgeGroupStat]:
    """Compute ordered age-group statistics matching the dataset summary buckets."""
    stats: list[AgeGroupStat] = []
    for age_group in AGE_GROUP_ORDER:
        subset = df[df["AgeGroup"] == age_group]
        if subset.empty:
            continue
        female = int((subset["Sex"] == "female").sum())
        male = int((subset["Sex"] == "male").sum())
        total = int(len(subset))
        survived = int(subset["Survived"].sum())
        stats.append(
            AgeGroupStat(
                age_group=age_group,
                female=female,
                male=male,
                total=total,
                survived=survived,
                survival_rate=round(survived / total, 4) if total else 0.0,
            )
        )
    return stats


def _predict_passengers(items: list[PassengerInput]) -> list[PredictionResult]:
    """Run feature construction and survival prediction for one or more passengers."""
    if state.model is None:
        load_artifacts()

    raw_rows = [
        {
            "Pclass": item.pclass,
            "Sex": item.sex,
            "Age": item.age,
            "SibSp": item.sibsp,
            "Parch": item.parch,
            "Fare": item.fare,
            "Embarked": item.embarked,
            "Name": item.name,
        }
        for item in items
    ]
    features = build_feature_frame(pd.DataFrame(raw_rows))
    probs = state.model.predict_proba(features)[:, 1]
    preds = (probs >= 0.5).astype(int)

    results: list[PredictionResult] = []
    for item, prob, pred in zip(items, probs, preds):
        survived = bool(int(pred))
        age_str = "" if item.age is None else str(item.age)
        results.append(
            PredictionResult(
                survived=survived,
                survival_label="Survived" if survived else "Did Not Survive",
                survival_probability=round(float(prob), 4),
                age_group=assign_age_group(age_str),
            )
        )
    return results


@app.get("/")
def root() -> dict[str, Any]:
    """Service overview and available endpoint index."""
    return {
        "service": "Titanic Dataset Analytics & Survival Prediction API",
        "dataset_rows": int(len(state.passengers_df)),
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "metrics": "/metrics",
            "analytics": "/analytics",
            "age_groups": "/analytics/age-groups",
            "passengers": "/passengers",
            "predict": "/predict",
            "predict_batch": "/predict/batch",
        },
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Container health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": state.model is not None,
        "passenger_records": int(len(state.passengers_df)),
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return model cross-validation metrics and metadata."""
    return state.metrics


@app.get("/analytics", response_model=AnalyticsResponse)
def get_analytics() -> AnalyticsResponse:
    """Return full survival analytics across sex, class, and age groups."""
    df = state.passengers_df
    total = int(len(df))
    total_survived = int(df["Survived"].sum())
    return AnalyticsResponse(
        total_passengers=total,
        total_survived=total_survived,
        overall_survival_rate=round(total_survived / total, 4) if total else 0.0,
        by_sex=_group_survival_breakdown(df, "Sex"),
        by_pclass=_group_survival_breakdown(df, "Pclass"),
        by_age_group=_build_age_group_stats(df),
    )


@app.get("/analytics/age-groups", response_model=list[AgeGroupStat])
def get_age_groups() -> list[AgeGroupStat]:
    """Return age-group demographic counts and survival rates."""
    return _build_age_group_stats(state.passengers_df)


@app.get("/passengers")
def list_passengers(
    age_group: Optional[str] = Query(None, description="Filter by AgeGroup (e.g. 20-30, Age missing)"),
    sex: Optional[str] = Query(None, description="Filter by sex (male or female)"),
    pclass: Optional[int] = Query(None, ge=1, le=3, description="Filter by ticket class (1, 2, or 3)"),
    survived: Optional[int] = Query(None, ge=0, le=1, description="Filter by survival (0 or 1)"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """Query passenger records with optional filters and pagination."""
    df = state.passengers_df
    if age_group is not None:
        df = df[df["AgeGroup"] == age_group]
    if sex is not None:
        df = df[df["Sex"].str.lower() == sex.strip().lower()]
    if pclass is not None:
        df = df[df["Pclass"] == pclass]
    if survived is not None:
        df = df[df["Survived"] == survived]

    total = int(len(df))
    page = df.iloc[offset : offset + limit].fillna("")
    return {
        "total_matches": total,
        "limit": limit,
        "offset": offset,
        "passengers": page.to_dict(orient="records"),
    }


@app.get("/passengers/{passenger_id}")
def get_passenger(passenger_id: int) -> dict[str, Any]:
    """Fetch a single passenger record by PassengerId."""
    match = state.passengers_df[state.passengers_df["PassengerId"] == passenger_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"PassengerId {passenger_id} not found")
    return match.iloc[0].fillna("").to_dict()


@app.post("/predict", response_model=PredictionResult)
def predict(passenger: PassengerInput) -> PredictionResult:
    """Predict survival outcome and probability for a single passenger."""
    return _predict_passengers([passenger])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict survival outcomes for a batch of passengers."""
    predictions = _predict_passengers(payload.passengers)
    survivors = sum(1 for item in predictions if item.survived)
    return BatchPredictionResponse(
        predictions=predictions,
        total=len(predictions),
        predicted_survivors=survivors,
    )
