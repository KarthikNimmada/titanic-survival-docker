"""Tests for dataset validation, model training, and FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import app, load_artifacts
from prepare_data import parse_raw_dataset, validate_counts


def test_raw_dataset_integrity() -> None:
    """Ensure all 891 passengers parse cleanly and match summary totals."""
    summary_rows, passenger_rows = parse_raw_dataset()
    validate_counts(summary_rows, passenger_rows)
    assert len(passenger_rows) == 891
    assert len(summary_rows) == 11


def test_api_endpoints() -> None:
    """Verify health, analytics, passenger lookup, and prediction endpoints."""
    load_artifacts()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["passenger_records"] == 891

        analytics = client.get("/analytics")
        assert analytics.status_code == 200
        data = analytics.json()
        assert data["total_passengers"] == 891
        assert data["by_sex"]["female"]["total"] == 314
        assert data["by_sex"]["male"]["total"] == 577

        passenger = client.get("/passengers/1")
        assert passenger.status_code == 200
        assert passenger.json()["PassengerId"] == 1

        missing = client.get("/passengers/9999")
        assert missing.status_code == 404

        pred = client.post(
            "/predict",
            json={
                "pclass": 1,
                "sex": "female",
                "age": 29,
                "sibsp": 0,
                "parch": 0,
                "fare": 100.0,
                "embarked": "C",
            },
        )
        assert pred.status_code == 200
        body = pred.json()
        assert body["age_group"] == "20-30"
        assert 0.0 <= body["survival_probability"] <= 1.0

        batch = client.post(
            "/predict/batch",
            json={
                "passengers": [
                    {"pclass": 1, "sex": "female", "age": 25, "fare": 120.0},
                    {"pclass": 3, "sex": "male", "age": 35, "fare": 7.5},
                ]
            },
        )
        assert batch.status_code == 200
        assert batch.json()["total"] == 2
