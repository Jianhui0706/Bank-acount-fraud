"""The three models, one file each:

    base.py                  ModelSpec, the interface shared by the three models
    logistic_regression.py   logistic regression (linear baseline, also used for the PCA test)
    random_forest.py         random forest
    xgboost_model.py         XGBoost (not xgboost.py, to avoid a clash with the library)

Get a model by name: get_model("xgboost")
"""

from fraud_detection.model.base import ModelSpec
from fraud_detection.model.logistic_regression import SPEC as LOGISTIC_REGRESSION
from fraud_detection.model.random_forest import SPEC as RANDOM_FOREST
from fraud_detection.model.xgboost_model import SPEC as XGBOOST

# From simple to complex
MODELS: dict[str, ModelSpec] = {
    spec.name: spec for spec in (LOGISTIC_REGRESSION, RANDOM_FOREST, XGBOOST)
}


def get_model(name: str) -> ModelSpec:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name]


__all__ = ["MODELS", "ModelSpec", "get_model"]
