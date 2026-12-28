"""Logistic regression (linear model, baseline).

How it works: each feature gets a weight; the weighted sum is squashed into 0-1 by a sigmoid.
Why: simple, fast, every weight can be explained. A complex model must clearly beat it.
It is also the model used to test whether adding PCA components helps.

    Class imbalance   class_weight="balanced"
    Tuned             regularisation strength C (always L2)
    Solver            lbfgs
    Preprocessing     median placeholder + standardisation + one-hot encoding (family="linear")

Why L1 is not tuned: L1 needs the saga solver, which had not converged after 100 iterations
(79 s) on 660,000 weighted rows. L2 with lbfgs converges in about 6 s per fold.
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from fraud_detection.config import RANDOM_STATE
from fraud_detection.model.base import ModelSpec, Params

DEFAULT_PARAMS: Params = {
    "C": 1.0,
    "max_iter": 500,
}


def suggest_params(trial) -> Params:
    return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}


def make_estimator(params: Params) -> LogisticRegression:
    # From scikit-learn 1.8 penalty="l2" is no longer written; the default l1_ratio=0 is L2
    return LogisticRegression(
        C=params["C"],
        solver="lbfgs",
        class_weight="balanced",
        max_iter=params["max_iter"],
        random_state=RANDOM_STATE,
    )


SPEC = ModelSpec(
    name="logistic_regression",
    display_name="Logistic Regression",
    family="linear",
    default_params=DEFAULT_PARAMS,
    suggest_params=suggest_params,
    make_estimator=make_estimator,
)
