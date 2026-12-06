"""后端入口。

本机运行（项目根目录）：
    uvicorn app.main:app --app-dir api --reload
接口文档：http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.repository import PostgresPredictionRepository, PredictionStore
from app.routers import health, model_info, predict, predictions, sample
from app.settings import Settings
from fraud_detection.inference import FraudPredictor

logger = logging.getLogger("fraud_api")


def create_app(
    settings: Settings | None = None,
    predictor: FraudPredictor | None = None,
    store: PredictionStore | None = None,
) -> FastAPI:
    """predictor 和 store 可以从外面传进来（测试用）；不传就按 settings 加载。"""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 启动时加载一次模型，之后每个请求只做预测，不重新训练
        app.state.predictor = predictor
        if app.state.predictor is None:
            try:
                app.state.predictor = FraudPredictor.load(settings.model_dir)
                logger.info("已加载模型 %s", app.state.predictor.model_version)
            except FileNotFoundError as e:
                logger.warning("模型没加载：%s", e)
        app.state.store = store or PostgresPredictionRepository(settings.database_url)
        app.state.store.init_schema()  # CREATE TABLE IF NOT EXISTS
        yield

    app = FastAPI(title="银行开户欺诈检测 API", version="0.1.0", lifespan=lifespan)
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
