"""GET /model/info: version, thresholds, metrics of the three models, SHAP importance, fairness.

The model performance page draws its charts from it. Content = model_info.json from training.
"""

from typing import Any

from fastapi import APIRouter

from app.dependencies import PredictorDep

router = APIRouter(tags=["model"])


@router.get("/model/info")
def model_info(predictor: PredictorDep) -> dict[str, Any]:
    return predictor.info
