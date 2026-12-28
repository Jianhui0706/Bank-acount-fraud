"""XGBoost.

The file is not called xgboost.py, to avoid a clash with the library.

How it works: many shallow trees grow one after another, each correcting what the previous ones
got wrong (gradient of the loss). Learning rate, regularisation and early stopping limit overfitting.
Why: usually the best on tabular data; handles missing values; scale_pos_weight handles imbalance.

    Class imbalance   scale_pos_weight (default = genuine rows / fraud rows in the training data)
    Early stopping    holds out a stratified 10% of the given training data, watches PR-AUC and
                 stops after early_stopping_rounds without improvement. Never sees validation months.
    Tuned             learning rate, depth, row and column sampling, class weight, early stopping rounds
    Preprocessing     NaN read directly + ordinal encoding (family="tree")
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from fraud_detection.config import RANDOM_STATE
from fraud_detection.model.base import ModelSpec, Params


class EarlyStoppingXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBClassifier wrapper that holds out its own early-stopping data in fit.

    It fits straight into a sklearn pipeline, so no other code has to deal with early stopping.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        scale_pos_weight: float | str = "balanced",
        early_stopping_rounds: int = 50,
        max_rounds: int = 2000,
        early_stopping_fraction: float = 0.1,
        n_jobs: int = -1,
        random_state: int = RANDOM_STATE,
    ):
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.max_rounds = max_rounds
        self.early_stopping_fraction = early_stopping_fraction
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X,
            y,
            test_size=self.early_stopping_fraction,
            stratify=y,
            random_state=self.random_state,
        )
        if self.scale_pos_weight == "balanced":
            self.scale_pos_weight_ = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
        else:
            self.scale_pos_weight_ = float(self.scale_pos_weight)

        self.model_ = XGBClassifier(
            n_estimators=self.max_rounds,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=self.scale_pos_weight_,
            early_stopping_rounds=self.early_stopping_rounds,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.model_.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
        self.best_iteration_ = int(self.model_.best_iteration)
        self.classes_ = np.array([0, 1])
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X)  # uses only the best round after early stopping

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


DEFAULT_PARAMS: Params = {
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": "balanced",
    "early_stopping_rounds": 50,
}


def suggest_params(trial) -> Params:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 100.0, log=True),
        "early_stopping_rounds": trial.suggest_int("early_stopping_rounds", 20, 100, step=10),
    }


def make_estimator(params: Params) -> EarlyStoppingXGBClassifier:
    return EarlyStoppingXGBClassifier(**params)


SPEC = ModelSpec(
    name="xgboost",
    display_name="XGBoost",
    family="tree",
    default_params=DEFAULT_PARAMS,
    suggest_params=suggest_params,
    make_estimator=make_estimator,
)
