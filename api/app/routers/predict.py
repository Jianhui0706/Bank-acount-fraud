"""POST /predict：顾客信息 → 风险概率、风险等级、开卡建议、前 5 个原因（用户故事 1、2、4）。

结果用 SQL 的 INSERT 写进 predictions 表（用户故事 3）。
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
