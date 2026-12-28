"""最终训练、定阈值、测试集评估、保存模型（3.3.5、3.4，工单 15–18）。

步骤：
    1. 读 tune.py 写的 models/best_params.json（每个模型的最佳超参数和 4 折平均分）
    2. 三个模型都用最佳超参数：
         a. 再跑一次 4 折 walk-forward，拿到 2–5 月的验证预测，用来定阈值
         b. 用 0–5 月全部数据重新训练
         c. 在 6–7 月测试集上只评估一次
    3. 最优模型按 4 折平均 Recall@5%FPR 选（不看测试集）
    4. 对最优模型：SHAP 全局重要性、年龄组公平性、阈值滑块曲线
    5. 三种模型的指标写进 MySQL 的 model_version、model_metric
    6. 保存到 models/：model.joblib、model_info.json、sample_applications.parquet、shap_background.parquet
       图保存到 reports/figures/

命令行（在项目根目录）：
    python -m fraud_detection.training.train_final
    python -m fraud_detection.training.train_final --use-defaults   # 还没调参时，用默认超参数先走通
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import __version__, config
from fraud_detection.data.schema import SYSTEM_FEATURES, TELLER_FEATURES, TELLER_OPTIONAL_FEATURES
from fraud_detection.database.results import save_model_results
from fraud_detection.evaluation.explain import ShapExplainer
from fraud_detection.evaluation.fairness import fpr_by_age_group
from fraud_detection.evaluation.thresholds import fit_thresholds, threshold_curve
from fraud_detection.model import MODELS
from fraud_detection.training.cross_validate import cross_validate_model
from fraud_detection.training.data import TrainTestData, load_train_test
from fraud_detection.training.tune import load_best_params
from fraud_detection.validation.metrics import rates_at_threshold, score_report

N_SAMPLE_APPLICATIONS = 500  # /sample 接口能抽到的测试集申请条数
N_SHAP_BACKGROUND = 500  # SHAP 参照数据条数（逻辑回归用）
N_SHAP_IMPORTANCE = 5_000  # 算全局重要性用的测试集条数


def _defaults_as_best_params() -> dict:
    return {
        "models": {name: {"params": {}, "cv_recall_at_5fpr": None} for name in MODELS},
        "best_model": None,
        "selection_rule": "未调参：用默认超参数，按本次 4 折平均 Recall@5%FPR 选",
    }


def train_and_evaluate(
    data: TrainTestData,
    best_params: dict,
    model_dir: Path,
    figure_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """跑完上面 2–5 步，返回 model_info（同时写入 model_dir）。"""
    say = print if verbose else (lambda *a, **k: None)
    results, fitted = [], {}

    for name, spec in MODELS.items():
        params = best_params["models"].get(name, {}).get("params", {})
        say(f"\n=== {spec.display_name} ===")
        cv = cross_validate_model(
            spec, data.X_train, data.y_train, data.month_train, params=params, verbose=verbose
        )
        thresholds = fit_thresholds(data.y_train.loc[cv.oof_scores.index], cv.oof_scores)

        pipeline = spec.build_pipeline(params).fit(data.X_train, data.y_train)
        test_scores = pipeline.predict_proba(data.X_test)[:, 1]
        test = score_report(data.y_test, test_scores)
        at_threshold = rates_at_threshold(data.y_test, test_scores, thresholds.high)
        say(
            f"  测试集（6–7 月）：Recall@5%FPR {test['recall_at_5fpr']:.4f}，PR-AUC {test['pr_auc']:.4f}；"
            f"用验证集定的高风险线：召回率 {at_threshold['recall']:.4f}，误报率 {at_threshold['fpr']:.4f}"
        )
        results.append(
            {
                "name": name,
                "display_name": spec.display_name,
                "params": {**spec.default_params, **params},
                "cv": {
                    "recall_at_5fpr": cv.mean_recall,
                    "pr_auc": cv.mean_pr_auc,
                    "folds": [
                        {k: f[k] for k in ("fold", "valid_month", "recall_at_5fpr", "pr_auc")}
                        for f in cv.folds
                    ],
                },
                "test": {
                    "recall_at_5fpr": test["recall_at_5fpr"],
                    "pr_auc": test["pr_auc"],
                    "recall_at_high_threshold": at_threshold["recall"],
                    "fpr_at_high_threshold": at_threshold["fpr"],
                },
                "thresholds": thresholds.to_dict(),
            }
        )
        fitted[name] = (pipeline, test_scores, thresholds)

    # 3. 选最优模型：只看交叉验证，不看测试集
    best_name = max(results, key=lambda r: r["cv"]["recall_at_5fpr"])["name"]
    if best_params.get("best_model") and best_params["best_model"] != best_name:
        say(
            f"注意：调参时选出的是 {best_params['best_model']}，本次重跑交叉验证分数最高的是 "
            f"{best_name}，以本次为准"
        )
    pipeline, test_scores, thresholds = fitted[best_name]
    say(f"\n最优模型：{MODELS[best_name].display_name}（4 折平均 Recall@5%FPR 最高）")

    # 4. SHAP、公平性、阈值曲线（都在测试集上）
    rng = np.random.default_rng(config.RANDOM_STATE)
    background = data.X_train.sample(
        min(N_SHAP_BACKGROUND, len(data.X_train)), random_state=config.RANDOM_STATE
    )
    explainer = ShapExplainer(pipeline, background)
    shap_rows = data.X_test.sample(
        min(N_SHAP_IMPORTANCE, len(data.X_test)), random_state=config.RANDOM_STATE
    )
    importance = explainer.global_importance(shap_rows)
    fairness = fpr_by_age_group(
        data.y_test, test_scores, data.X_test["customer_age"], thresholds.high
    )
    say(
        "年龄组误报率："
        + "，".join(f"{g['group']} {g['fpr']:.4f}" for g in fairness["groups"])
        + f"，比值 {fairness['fpr_ratio']:.3f}"
    )

    trained_at = datetime.now()
    info = {
        "model_version": f"{best_name}-{trained_at:%Y%m%d-%H%M}",
        "code_version": __version__,
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "best_model": best_name,
        "best_model_display_name": MODELS[best_name].display_name,
        "selection_rule": best_params.get("selection_rule", "4 折平均 Recall@5%FPR 最高"),
        "data": {
            "train_months": list(config.TRAIN_MONTHS),
            "test_months": list(config.TEST_MONTHS),
            "n_train": int(len(data.X_train)),
            "n_test": int(len(data.X_test)),
            "train_fraud_rate": float(data.y_train.mean()),
            "test_fraud_rate": float(data.y_test.mean()),
        },
        "models": results,
        "thresholds": thresholds.to_dict(),
        "threshold_curve": threshold_curve(
            data.y_test, test_scores, include=(thresholds.medium, thresholds.high)
        ),
        "shap_importance": importance.head(20).to_dict(orient="records"),
        "fairness": fairness,
        "features": {
            "teller": TELLER_FEATURES,
            "teller_optional": TELLER_OPTIONAL_FEATURES,
            "system": SYSTEM_FEATURES,
        },
    }

    # 5. 保存
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / config.MODEL_FILE)
    (model_dir / config.INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2))
    background.to_parquet(model_dir / config.BACKGROUND_FILE)
    sample_idx = rng.choice(
        len(data.X_test), min(N_SAMPLE_APPLICATIONS, len(data.X_test)), replace=False
    )
    data.X_test.iloc[np.sort(sample_idx)].reset_index(drop=True).to_parquet(
        model_dir / config.SAMPLE_FILE
    )
    say(f"已保存到 {model_dir}")

    if figure_dir is not None:
        _save_figures(info, importance, figure_dir)
        say(f"图已保存到 {figure_dir}")
    return info


def _save_figures(info: dict, importance: pd.DataFrame, figure_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    figure_dir.mkdir(parents=True, exist_ok=True)

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["label_zh"], top["mean_abs_shap"], color="#4C78A8")
    ax.set_xlabel("平均 |SHAP 值|")
    ax.set_title(f"SHAP 特征重要性（{info['best_model_display_name']}，6–7 月测试集）")
    fig.tight_layout()
    fig.savefig(figure_dir / "shap_importance.png", dpi=150)
    plt.close(fig)

    table = pd.DataFrame(
        [
            {
                "模型": m["display_name"],
                "交叉验证 Recall@5%FPR": m["cv"]["recall_at_5fpr"],
                "交叉验证 PR-AUC": m["cv"]["pr_auc"],
                "测试集 Recall@5%FPR": m["test"]["recall_at_5fpr"],
                "测试集 PR-AUC": m["test"]["pr_auc"],
                "测试集 高风险线召回率": m["test"]["recall_at_high_threshold"],
                "测试集 高风险线误报率": m["test"]["fpr_at_high_threshold"],
            }
            for m in info["models"]
        ]
    )
    table.to_csv(figure_dir.parent / "model_comparison.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="最终训练、定阈值、测试集评估、保存模型")
    parser.add_argument("--use-defaults", action="store_true", help="不读调参结果，用默认超参数")
    parser.add_argument("--sample-frac", type=float, default=None, help="只用一部分数据试跑")
    args = parser.parse_args()

    best_params = _defaults_as_best_params() if args.use_defaults else load_best_params()
    data = load_train_test(sample_frac=args.sample_frac)
    info = train_and_evaluate(data, best_params, config.MODEL_DIR, config.FIGURE_DIR)
    if args.sample_frac:
        print("试跑结果不写进数据库")
    else:
        save_model_results(info)
        print("指标已写进数据库（model_version、model_metric）")


if __name__ == "__main__":
    main()
