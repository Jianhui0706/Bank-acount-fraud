"""GET /model/info：模型版本、阈值、三种模型的对比指标、SHAP 重要性、年龄组误报率。

模型效果展示页用它画图（用户故事 5、6）。内容就是训练时保存的 model_info.json。
"""

from typing import Any

from fastapi import APIRouter

from app.dependencies import PredictorDep

router = APIRouter(tags=["model"])


@router.get("/model/info")
def model_info(predictor: PredictorDep) -> dict[str, Any]:
    return predictor.info
