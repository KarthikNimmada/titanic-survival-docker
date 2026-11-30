"""Pydantic schemas for Titanic survival prediction and dataset analytics."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PassengerInput(BaseModel):
    """Input features for a single passenger survival prediction."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "pclass": 1,
                "sex": "female",
                "age": 29.0,
                "sibsp": 0,
                "parch": 0,
                "fare": 85.0,
                "embarked": "C",
                "name": "Cumings, Mrs. John Bradley",
            }
        }
    )

    pclass: Literal[1, 2, 3] = Field(..., description="Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)")
    sex: Literal["male", "female"] = Field(..., description="Passenger sex")
    age: Optional[float] = Field(None, ge=0.0, le=120.0, description="Age in years (omit if unknown)")
    sibsp: int = Field(0, ge=0, le=20, description="Number of siblings/spouses aboard")
    parch: int = Field(0, ge=0, le=20, description="Number of parents/children aboard")
    fare: Optional[float] = Field(None, ge=0.0, description="Passenger fare paid")
    embarked: Optional[Literal["S", "C", "Q"]] = Field("S", description="Port of embarkation (S, C, Q)")
    name: Optional[str] = Field(None, description="Optional passenger name for title extraction")


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload containing multiple passengers."""

    passengers: list[PassengerInput] = Field(..., min_length=1, max_length=500)


class PredictionResult(BaseModel):
    """Survival prediction response for a single passenger."""

    survived: bool
    survival_label: Literal["Survived", "Did Not Survive"]
    survival_probability: float = Field(..., ge=0.0, le=1.0)
    age_group: str


class BatchPredictionResponse(BaseModel):
    """Aggregated response for batch predictions."""

    predictions: list[PredictionResult]
    total: int
    predicted_survivors: int


class AgeGroupStat(BaseModel):
    """Age group demographic and survival summary."""

    age_group: str
    female: int
    male: int
    total: int
    survived: int
    survival_rate: float


class AnalyticsResponse(BaseModel):
    """Full dataset analytics summary."""

    total_passengers: int
    total_survived: int
    overall_survival_rate: float
    by_sex: dict[str, dict[str, float | int]]
    by_pclass: dict[str, dict[str, float | int]]
    by_age_group: list[AgeGroupStat]
