"""Random forest.

How it works: many deep trees (low bias, high variance), each seeing a random part of the rows
and features; averaging them brings the variance down.
Why: learns combinations such as "suspicious only when several conditions occur together",
needs no standardisation, reads NaN directly (scikit-learn 1.4+), robust to outliers.

    Class imbalance   class_weight="balanced_subsample"
    Run time          each tree only uses a max_samples share of the rows (TRAIN_SAMPLE_FRACTION)
    Tuned             number of trees, maximum depth, minimum leaf size, feature share per split
    Preprocessing     NaN read directly + ordinal encoding (family="tree")
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from fraud_detection.config import RANDOM_STATE
from fraud_detection.model.base import ModelSpec, Params

# Share of the training rows drawn for each tree: about 160,000 of 800,000, to limit run time
TRAIN_SAMPLE_FRACTION = 0.2

DEFAULT_PARAMS: Params = {
    "n_estimators": 300,
    "max_depth": 16,
    "min_samples_leaf": 20,
    "max_features": "sqrt",
}


def suggest_params(trial) -> Params:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 6, 24),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 200, log=True),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
    }


def make_estimator(params: Params) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        max_samples=TRAIN_SAMPLE_FRACTION,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


SPEC = ModelSpec(
    name="random_forest",
    display_name="Random Forest",
    family="tree",
    default_params=DEFAULT_PARAMS,
    suggest_params=suggest_params,
    make_estimator=make_estimator,
)
