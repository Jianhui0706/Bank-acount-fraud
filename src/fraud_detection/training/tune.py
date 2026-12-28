"""Tune hyperparameters with Optuna.

Every set of hyperparameters is scored by the 4-fold mean Recall@5%FPR; Optuna uses earlier results
to choose the next set. The number of trials per model is limited and all trials go to MLflow.
The best model and hyperparameters are written to models/best_params.json for train_final.py.

Command line (in the project root):
    python -m fraud_detection.training.tune --model all --n-trials 20
    python -m fraud_detection.training.tune --model xgboost --n-trials 40 --timeout 3600

Progress is stored in optuna.db: run the same command again to continue after an interruption.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from fraud_detection import config
from fraud_detection.model import MODELS, ModelSpec, get_model
from fraud_detection.training.cross_validate import cross_validate_model
from fraud_detection.training.data import TrainTestData, load_train_test
from fraud_detection.training.tracking import log_cv_result, mlflow_run


def completed_trials(study) -> list:
    """Finished trials, without any that were interrupted halfway."""
    return [t for t in study.trials if t.value is not None]


def tune_model(
    spec: ModelSpec,
    data: TrainTestData,
    n_trials: int,
    timeout: int | None = None,
    experiment: str | None = "tuning",
    storage: str | None = None,
):
    """Return the Optuna study; best_params is the best set, best_value its 4-fold mean score."""
    import optuna

    def objective(trial: optuna.Trial) -> float:
        params = spec.suggest_params(trial)
        with mlflow_run(experiment, run_name=f"{spec.name} · trial {trial.number}", nested=True):
            result = cross_validate_model(
                spec, data.X_train, data.y_train, data.month_train, params=params
            )
            if experiment:
                log_cv_result(result, {"trial": trial.number})
        trial.set_user_attr("cv_pr_auc", result.mean_pr_auc)
        trial.set_user_attr("fold_recall_at_5fpr", [f["recall_at_5fpr"] for f in result.folds])
        print(
            f"  Trial {trial.number}: Recall@5%FPR {result.mean_recall:.4f}, "
            f"PR-AUC {result.mean_pr_auc:.4f}, {params}"
        )
        return result.mean_recall

    study = optuna.create_study(
        study_name=spec.name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
        storage=storage,
        load_if_exists=storage is not None,
    )
    with mlflow_run(experiment, run_name=f"{spec.name} · Optuna"):
        # Finished trials count towards n_trials, so continuing after an interruption adds no extra
        remaining = max(n_trials - len(completed_trials(study)), 0)
        study.optimize(objective, n_trials=remaining, timeout=timeout)
    return study


def save_best_params(studies: dict, model_dir: Path) -> dict:
    """Write best_params.json and select the model with the best 4-fold mean Recall@5%FPR."""
    path = model_dir / config.BEST_PARAMS_FILE
    summary = json.loads(path.read_text()) if path.exists() else {"models": {}}
    for name, study in studies.items():
        best = study.best_trial
        summary["models"][name] = {
            "params": best.params,
            "cv_recall_at_5fpr": best.value,
            "cv_pr_auc": best.user_attrs.get("cv_pr_auc"),
            "fold_recall_at_5fpr": best.user_attrs.get("fold_recall_at_5fpr"),
            "n_trials": len(completed_trials(study)),
        }
    summary["best_model"] = max(
        summary["models"], key=lambda m: summary["models"][m]["cv_recall_at_5fpr"]
    )
    summary["selection_rule"] = "Best 4-fold walk-forward mean Recall@5%FPR (test set not used)"
    summary["updated_at"] = datetime.now().isoformat(timespec="seconds")
    model_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def load_best_params(model_dir: Path | None = None) -> dict:
    path = Path(model_dir or config.MODEL_DIR) / config.BEST_PARAMS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found, run python -m fraud_detection.training.tune first"
        )
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune hyperparameters with Optuna")
    parser.add_argument("--model", default="all", choices=["all", *MODELS])
    parser.add_argument("--n-trials", type=int, default=20, help="maximum trials per model")
    parser.add_argument("--timeout", type=int, default=None, help="maximum seconds per model")
    parser.add_argument(
        "--sample-frac", type=float, default=None, help="quick trial on part of the data"
    )
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    data = load_train_test(sample_frac=args.sample_frac)
    storage = f"sqlite:///{config.PROJECT_ROOT / 'optuna.db'}"
    specs = list(MODELS.values()) if args.model == "all" else [get_model(args.model)]
    studies = {}
    for spec in specs:
        print(f"\n=== {spec.display_name}: up to {args.n_trials} trials ===")
        studies[spec.name] = tune_model(
            spec,
            data,
            n_trials=args.n_trials,
            timeout=args.timeout,
            experiment=None if args.no_mlflow else "tuning",
            storage=storage,
        )

    summary = save_best_params(studies, config.MODEL_DIR)
    print("\nBest 4-fold mean score per model:")
    for name, info in summary["models"].items():
        print(
            f"  {MODELS[name].display_name}: Recall@5%FPR {info['cv_recall_at_5fpr']:.4f}, "
            f"PR-AUC {info['cv_pr_auc']:.4f} ({info['n_trials']} trials)"
        )
    print(f"Selected model: {MODELS[summary['best_model']].display_name}")
    print(f"Written to {config.MODEL_DIR / config.BEST_PARAMS_FILE}")


if __name__ == "__main__":
    main()
