"""Hand the model and database objects created at startup to the endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request

from app.db.repository import PredictionStore
from fraud_detection.inference import FraudPredictor


def get_predictor(request: Request) -> FraudPredictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train it first (python -m fraud_detection.training.train_final), "
            "check that models/ contains model.joblib, then restart the backend",
        )
    return predictor


def get_store(request: Request) -> PredictionStore:
    return request.app.state.store


# Endpoints simply declare predictor: PredictorDep, store: StoreDep
PredictorDep = Annotated[FraudPredictor, Depends(get_predictor)]
StoreDep = Annotated[PredictionStore, Depends(get_store)]
