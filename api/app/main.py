"""Backend entry point.

Run locally (in the project root):
    uvicorn app.main:app --app-dir api --reload
API documentation: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.repository import MySQLPredictionRepository, PredictionStore
from app.routers import health, model_info, predict, predictions, sample
from app.settings import Settings
from fraud_detection.inference import FraudPredictor

logger = logging.getLogger("fraud_api")


def create_app(
    settings: Settings | None = None,
    predictor: FraudPredictor | None = None,
    store: PredictionStore | None = None,
) -> FastAPI:
    """Tests can pass in predictor and store; otherwise they are loaded from the settings."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model once at startup; requests only predict and never retrain
        app.state.predictor = predictor
        if app.state.predictor is None:
            try:
                app.state.predictor = FraudPredictor.load(settings.model_dir)
                logger.info("Model loaded: %s", app.state.predictor.model_version)
            except FileNotFoundError as e:
                logger.warning("Model not loaded: %s", e)
        app.state.store = store or MySQLPredictionRepository(settings.database_url)
        app.state.store.init_schema()  # CREATE TABLE IF NOT EXISTS
        yield

    app = FastAPI(
        title="Bank Account Opening Fraud Detection API", version="0.1.0", lifespan=lifespan
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    for router in (
        health.router,
        predict.router,
        model_info.router,
        predictions.router,
        sample.router,
    ):
        app.include_router(router)
    return app


app = create_app()
