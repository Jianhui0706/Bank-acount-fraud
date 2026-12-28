"""MLflow logging of all cross-validation and tuning runs.

View the runs (in the project root):
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from fraud_detection import config


def setup_mlflow(experiment: str):
    import mlflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment)
    return mlflow


@contextmanager
def mlflow_run(experiment: str | None, run_name: str, nested: bool = False):
    """No logging when experiment is None (unit tests and quick trials)."""
    if experiment is None:
        yield None
        return
    mlflow = setup_mlflow(experiment)
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        yield run


def log_cv_result(result, extra_params: dict[str, Any] | None = None) -> None:
    """Log hyperparameters, fold scores and mean scores to the active MLflow run."""
    import mlflow

    if mlflow.active_run() is None:
        return
    params = {**result.params, **(extra_params or {})}
    mlflow.log_params({k: str(v) for k, v in params.items()})
    for fold in result.folds:
        step = fold["fold"]
        mlflow.log_metric("fold_recall_at_5fpr", fold["recall_at_5fpr"], step=step)
        mlflow.log_metric("fold_pr_auc", fold["pr_auc"], step=step)
    mlflow.log_metrics({"cv_recall_at_5fpr": result.mean_recall, "cv_pr_auc": result.mean_pr_auc})
