"""The interface shared by the three models.

Each model file (logistic_regression.py, random_forest.py, xgboost_model.py) defines a ModelSpec
with four things:

    family          which preprocessing to use ('linear' or 'tree', see preprocessing/pipeline.py)
    default_params  hyperparameters used without tuning
    suggest_params  how Optuna searches the hyperparameters
    make_estimator  builds the model from a set of hyperparameters

Cross-validation, tuning and final training then run the same code for all three: a fair comparison.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from sklearn.pipeline import Pipeline

from fraud_detection.preprocessing.features import NEW_FEATURES
from fraud_detection.preprocessing.pipeline import ModelFamily, build_preprocessor

Params = dict[str, Any]


@dataclass(frozen=True)
class ModelSpec:
    name: str  # name used in code, e.g. "xgboost"
    display_name: str  # name shown on the page and in the report, e.g. "XGBoost"
    family: ModelFamily
    default_params: Params
    suggest_params: Callable[[Any], Params]  # takes an optuna.Trial
    make_estimator: Callable[[Params], Any]

    def build_pipeline(
        self,
        params: Params | None = None,
        new_features: Sequence[str] = NEW_FEATURES,
        pca_components: int | None = None,
    ) -> Pipeline:
        """Preprocessing + model in one pipeline. Both are fitted on the given training data only."""
        merged = {**self.default_params, **(params or {})}
        return Pipeline(
            [
                ("preprocess", build_preprocessor(self.family, new_features, pca_components)),
                ("model", self.make_estimator(merged)),
            ]
        )
