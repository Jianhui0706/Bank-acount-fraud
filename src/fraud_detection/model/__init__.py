"""3.3 三种模型，每个模型一个文件：

    base.py                  三个模型共用的接口 ModelSpec
    logistic_regression.py   逻辑回归（线性模型，基线，含 PCA 对比）
    random_forest.py         随机森林
    xgboost_model.py         XGBoost（不叫 xgboost.py，避免和 xgboost 库重名）

用名字取模型：get_model("xgboost")
"""

from fraud_detection.model.base import ModelSpec
from fraud_detection.model.logistic_regression import SPEC as LOGISTIC_REGRESSION
from fraud_detection.model.random_forest import SPEC as RANDOM_FOREST
from fraud_detection.model.xgboost_model import SPEC as XGBOOST

# 从简单到复杂（3.3 的顺序）
MODELS: dict[str, ModelSpec] = {
    spec.name: spec for spec in (LOGISTIC_REGRESSION, RANDOM_FOREST, XGBOOST)
}


def get_model(name: str) -> ModelSpec:
    if name not in MODELS:
        raise ValueError(f"未知模型 {name!r}，可选：{list(MODELS)}")
    return MODELS[name]


__all__ = ["MODELS", "ModelSpec", "get_model"]
