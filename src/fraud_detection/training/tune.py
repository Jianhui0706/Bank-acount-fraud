"""Optuna 调超参数（3.3.5，工单 14）。

每试一组超参数，就用 4 折 walk-forward 算平均 Recall@5%FPR 作为得分；Optuna 参考前面的结果
决定下一组试什么。每个模型限定试验次数，所有试验记录到 MLflow。最后比较三种模型的最佳得分，
选出最优模型，结果写进 models/best_params.json，供 train_final.py 使用。

命令行（在项目根目录）：
    python -m fraud_detection.training.tune --model all --n-trials 20
    python -m fraud_detection.training.tune --model xgboost --n-trials 40 --timeout 3600

Optuna 的进度存在 optuna.db，中断后用同样的命令再跑会接着之前的试验继续。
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
    """跑完的试验；不含中断时跑到一半的。"""
    return [t for t in study.trials if t.value is not None]


def tune_model(
    spec: ModelSpec,
    data: TrainTestData,
    n_trials: int,
    timeout: int | None = None,
    experiment: str | None = "tuning",
    storage: str | None = None,
):
    """返回 Optuna study；study.best_params 是最好的一组，study.best_value 是它的 4 折平均分。"""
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
            f"  试验 {trial.number}：Recall@5%FPR {result.mean_recall:.4f}，"
            f"PR-AUC {result.mean_pr_auc:.4f}，{params}"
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
        # 已经跑完的试验算在 n_trials 里，中断后接着跑不会多跑（中断时跑到一半的那组不算）
        remaining = max(n_trials - len(completed_trials(study)), 0)
        study.optimize(objective, n_trials=remaining, timeout=timeout)
    return study


def save_best_params(studies: dict, model_dir: Path) -> dict:
    """把每个模型的最佳超参数和得分写进 best_params.json，并按 4 折平均 Recall@5%FPR 选出最优模型。"""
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
    summary["selection_rule"] = "4 折 walk-forward 平均 Recall@5%FPR 最高（不看测试集）"
    summary["updated_at"] = datetime.now().isoformat(timespec="seconds")
    model_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def load_best_params(model_dir: Path | None = None) -> dict:
    path = Path(model_dir or config.MODEL_DIR) / config.BEST_PARAMS_FILE
    if not path.exists():
        raise FileNotFoundError(f"没找到 {path}，请先运行 python -m fraud_detection.training.tune")
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna 调超参数")
    parser.add_argument("--model", default="all", choices=["all", *MODELS])
    parser.add_argument("--n-trials", type=int, default=20, help="每个模型最多试多少组超参数")
    parser.add_argument("--timeout", type=int, default=None, help="每个模型最多跑多少秒")
    parser.add_argument("--sample-frac", type=float, default=None, help="只用一部分数据试跑")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    data = load_train_test(sample_frac=args.sample_frac)
    storage = f"sqlite:///{config.PROJECT_ROOT / 'optuna.db'}"
    specs = list(MODELS.values()) if args.model == "all" else [get_model(args.model)]
    studies = {}
    for spec in specs:
        print(f"\n=== {spec.display_name}：最多 {args.n_trials} 组超参数 ===")
        studies[spec.name] = tune_model(
            spec,
            data,
            n_trials=args.n_trials,
            timeout=args.timeout,
            experiment=None if args.no_mlflow else "tuning",
            storage=storage,
        )

    summary = save_best_params(studies, config.MODEL_DIR)
    print("\n各模型最佳 4 折平均分：")
    for name, info in summary["models"].items():
        print(
            f"  {MODELS[name].display_name}: Recall@5%FPR {info['cv_recall_at_5fpr']:.4f}，"
            f"PR-AUC {info['cv_pr_auc']:.4f}（{info['n_trials']} 组）"
        )
    print(f"最优模型：{MODELS[summary['best_model']].display_name}")
    print(f"已写入 {config.MODEL_DIR / config.BEST_PARAMS_FILE}")


if __name__ == "__main__":
    main()
