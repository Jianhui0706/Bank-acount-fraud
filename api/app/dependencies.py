"""从 app.state 取出启动时加载好的模型和数据库对象，给各个接口用。"""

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
            detail="模型还没加载：请先在本机训练（python -m fraud_detection.training.train_final），"
            "确认 models/ 里有 model.joblib 后重启后端",
        )
    return predictor


def get_store(request: Request) -> PredictionStore:
    return request.app.state.store


# 接口函数里直接写 predictor: PredictorDep、store: StoreDep
PredictorDep = Annotated[FraudPredictor, Depends(get_predictor)]
StoreDep = Annotated[PredictionStore, Depends(get_store)]
