"""GET /health: health check."""

from fastapi import APIRouter, Request

from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor = request.app.state.predictor
    database_ok = request.app.state.store.ping()
    model_loaded = predictor is not None
    return HealthResponse(
        status="ok" if model_loaded and database_ok else "degraded",
        model_loaded=model_loaded,
        model_version=predictor.model_version if model_loaded else None,
        database=database_ok,
    )
