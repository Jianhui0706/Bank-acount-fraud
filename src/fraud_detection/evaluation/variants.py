"""第五部分 后期优化：在 5 个 Variant 数据集上测试模型（工单 29，SCRUM-42）。

不重新训练：用 Base 0–5 月上训练好的模型、同一个预处理 Pipeline、同一个阈值，
分别在 Base 和 Variant I–V 的 6–7 月上预测，算和 3.4 一样的指标：

    Recall@5%FPR、PR-AUC        在这个数据集上重新算（不依赖阈值）
    高风险线的召回率和误报率      用 Base 上定的阈值，看换了数据后误报率还是不是 5% 左右
    两个年龄组的误报率及其比值    同一个阈值

Variant III、V 多出的 x1、x2 在预测前去掉（loader.split_features_target 只取 30 个特征）。

命令行（在项目根目录，先运行 python -m fraud_detection.data.loader --all）：
    python -m fraud_detection.evaluation.variants
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fraud_detection import config
from fraud_detection.data.loader import DATASET_FILES, load_dataset, split_features_target
from fraud_detection.database.results import save_variant_results
from fraud_detection.evaluation.fairness import fpr_by_age_group
from fraud_detection.inference.predictor import FraudPredictor
from fraud_detection.validation.metrics import rates_at_threshold, score_report


def evaluate_dataset(predictor: FraudPredictor, df: pd.DataFrame) -> dict:
    test = df[df["month"].isin(config.TEST_MONTHS)]
    X, y, _ = split_features_target(test)
    scores = predictor.pipeline.predict_proba(X)[:, 1]
    report = score_report(y, scores)
    high = predictor.thresholds.high
    at_high = rates_at_threshold(y, scores, high)
    fairness = fpr_by_age_group(y, scores, X["customer_age"], high)
    groups = {g["group"]: g["fpr"] for g in fairness["groups"]}
    return {
        "n": len(X),
        "fraud_rate": float(y.mean()),
        "recall_at_5fpr": report["recall_at_5fpr"],
        "pr_auc": report["pr_auc"],
        "recall_at_base_threshold": at_high["recall"],
        "fpr_at_base_threshold": at_high["fpr"],
        **{f"fpr_age_{g}": v for g, v in groups.items()},
        "fpr_ratio": fairness["fpr_ratio"],
    }


def evaluate_variants(
    model_dir: Path | None = None, data_dir: Path | None = None, datasets: list[str] | None = None
) -> pd.DataFrame:
    predictor = FraudPredictor.load(model_dir)
    rows = []
    for name in datasets or list(DATASET_FILES):
        print(f"{name} …")
        rows.append({"dataset": name, **evaluate_dataset(predictor, load_dataset(name, data_dir))})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Base 和 Variant I–V 的 6–7 月上测试模型")
    parser.add_argument(
        "--output", type=Path, default=config.FIGURE_DIR.parent / "variants_results.csv"
    )
    args = parser.parse_args()

    table = evaluate_variants()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    save_variant_results(FraudPredictor.load().model_version, table)
    print(f"已保存到 {args.output}，并写进数据库的 model_metric")


if __name__ == "__main__":
    main()
