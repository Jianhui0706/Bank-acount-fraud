"""POST /predict: customer details -> risk score, risk level, recommendation, top 5 reasons.

The result is written to the predictions table with an SQL INSERT.
"""

from fastapi import APIRouter

from app.dependencies import PredictorDep, StoreDep
from app.schemas import PredictRequest, PredictResponse

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, predictor: PredictorDep, store: StoreDep) -> PredictResponse:
    features = request.features.model_dump()
    result = predictor.predict_one(features)
    record = {
        "channel": request.channel,
        "model_version": predictor.model_version,
        "features": features,
        **result.to_dict(),
    }
    prediction_id, created_at = store.insert(record)
    return PredictResponse(id=prediction_id, created_at=created_at, **record)
