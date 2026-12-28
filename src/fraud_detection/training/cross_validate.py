"""Score a model with 4-fold walk-forward validation.

Each fold fits preprocessing and model on its training months and scores the validation month.
The mean of the 4 folds is the score. All models use the same folds and the same metrics.

Command line (in the project root):
    # 4-fold baseline of the three models with default hyperparameters
    python -m fraud_detection.training.cross_validate --model all

    # Logistic regression with and without PCA components
    python -m fraud_detection.training.cross_validate --model logistic_regression --pca 5

    # Do the new features help? (none / all / all but one)
    python -m fraud_detection.training.cross_validate --model xgboost --feature-ablation

    # Quick trial on part of each month (never for final results)
    python -m fraud_detection.training.cross_validate --model all --sample-frac 0.1
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraud_detection.model import MODELS, ModelSpec, get_model
from fraud_detection.model.base import Params
from fraud_detection.preprocessing.features import NEW_FEATURES
from fraud_detection.training.data import load_train_test
from fraud_detection.training.tracking import log_cv_result, mlflow_run
from fraud_detection.validation.metrics import score_report
from fraud_detection.validation.splits import WalkForwardSplit


@dataclass
class CVResult:
    model: str
    params: Params
    folds: list[dict] = field(default_factory=list)
    # Predicted score of every validation application (months 2-5), used to set the thresholds
    oof_scores: pd.Series | None = None

    @property
    def mean_recall(self) -> float:
        return float(np.mean([f["recall_at_5fpr"] for f in self.folds]))

    @property
    def mean_pr_auc(self) -> float:
        return float(np.mean([f["pr_auc"] for f in self.folds]))

    def fold_table(self) -> pd.DataFrame:
        table = pd.DataFrame(self.folds)
        mean = {"fold": "mean", "recall_at_5fpr": self.mean_recall, "pr_auc": self.mean_pr_auc}
        return pd.concat([table, pd.DataFrame([mean])], ignore_index=True)


def cross_validate_model(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    month: pd.Series,
    params: Params | None = None,
    new_features: Sequence[str] = NEW_FEATURES,
    pca_components: int | None = None,
    cv: WalkForwardSplit | None = None,
    verbose: bool = False,
) -> CVResult:
    """X, y and month must only contain months 0-5; never pass the test months 6-7."""
    if month.max() >= 6:
        raise ValueError("Cross-validation uses months 0-5 only; months 6-7 are the final test")
    cv = cv or WalkForwardSplit()
    result = CVResult(model=spec.name, params={**spec.default_params, **(params or {})})
    oof = pd.Series(np.nan, index=X.index, dtype="float64")

    for fold_no, (train_idx, valid_idx) in enumerate(cv.split(X, y, groups=month), start=1):
        pipeline = spec.build_pipeline(params, new_features, pca_components)
        started = time.perf_counter()
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        fit_seconds = time.perf_counter() - started

        scores = pipeline.predict_proba(X.iloc[valid_idx])[:, 1]
        oof.iloc[valid_idx] = scores
        y_valid = y.iloc[valid_idx]
        report = score_report(y_valid, scores)
        result.folds.append(
            {
                "fold": fold_no,
                "train_months": f"0-{int(month.iloc[train_idx].max())}",
                "valid_month": int(month.iloc[valid_idx].iloc[0]),
                "n_train": len(train_idx),
                "n_valid": len(valid_idx),
                "n_fraud_valid": int(y_valid.sum()),
                **report,
                "fit_seconds": round(fit_seconds, 1),
            }
        )
        if verbose:
            print(
                f"  Fold {fold_no}, validate month {result.folds[-1]['valid_month']}: "
                f"Recall@5%FPR {report['recall_at_5fpr']:.4f}, PR-AUC {report['pr_auc']:.4f} "
                f"(fit {fit_seconds:.0f} s)"
            )

    result.oof_scores = oof.dropna()
    return result


# ---------------- Command line ----------------


def _run(spec, data, label, experiment, verbose=True, **kwargs) -> CVResult:
    print(f"\n{spec.display_name} · {label}")
    with mlflow_run(experiment, run_name=f"{spec.name} · {label}"):
        result = cross_validate_model(
            spec, data.X_train, data.y_train, data.month_train, verbose=verbose, **kwargs
        )
        extra = {
            "setting": label,
            "new_features": ",".join(kwargs.get("new_features", NEW_FEATURES)) or "none",
            "pca_components": kwargs.get("pca_components") or 0,
        }
        if experiment:
            log_cv_result(result, extra)
    print(f"  4-fold mean: Recall@5%FPR {result.mean_recall:.4f}, PR-AUC {result.mean_pr_auc:.4f}")
    return result


def _summary(rows: list[tuple[str, CVResult]]) -> None:
    table = pd.DataFrame(
        [
            {"Setting": label, "Recall@5%FPR": r.mean_recall, "PR-AUC": r.mean_pr_auc}
            for label, r in rows
        ]
    )
    print("\nSummary (4-fold mean):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="4-fold walk-forward cross-validation")
    parser.add_argument("--model", default="all", choices=["all", *MODELS])
    parser.add_argument("--pca", type=int, default=None, help="PCA components to add and compare")
    parser.add_argument("--feature-ablation", action="store_true", help="compare the new features")
    parser.add_argument("--sample-frac", type=float, default=None, help="use part of each month")
    parser.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    args = parser.parse_args()

    experiment = None if args.no_mlflow else "cross_validation"
    data = load_train_test(sample_frac=args.sample_frac)
    print(f"Months 0-5: {len(data.X_train):,} rows, {int(data.y_train.sum()):,} fraud")
    specs = list(MODELS.values()) if args.model == "all" else [get_model(args.model)]

    rows: list[tuple[str, CVResult]] = []
    for spec in specs:
        if args.feature_ablation:
            settings = [("no new features", ()), ("all new features", NEW_FEATURES)]
            settings += [
                (f"without {f}", tuple(x for x in NEW_FEATURES if x != f)) for f in NEW_FEATURES
            ]
            for label, features in settings:
                r = _run(spec, data, label, experiment, new_features=features)
                rows.append((f"{spec.display_name} · {label}", r))
        elif args.pca:
            if spec.family != "linear":
                print(
                    f"\n{spec.display_name}: PCA is only tested with logistic regression, skipped"
                )
                continue
            for label, n in [("no PCA", None), (f"{args.pca} PCA components", args.pca)]:
                r = _run(spec, data, label, experiment, pca_components=n)
                rows.append((f"{spec.display_name} · {label}", r))
        else:
            rows.append(
                (spec.display_name, _run(spec, data, "default hyperparameters", experiment))
            )
    _summary(rows)


if __name__ == "__main__":
    main()
