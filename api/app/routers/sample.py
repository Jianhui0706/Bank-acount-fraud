"""GET /sample: one application from the test months 6-7, for the "Load sample customer" button."""

from fastapi import APIRouter

from app.dependencies import PredictorDep
from app.schemas import SampleResponse

router = APIRouter(tags=["sample"])


@router.get("/sample", response_model=SampleResponse)
def sample(predictor: PredictorDep, seed: int | None = None) -> SampleResponse:
    return SampleResponse(features=predictor.sample_application(seed=seed))
