"""Test the model on the 5 Variant datasets.

No retraining: the model, pipeline and thresholds fitted on Base months 0-5 are applied to
months 6-7 of Base and Variant I-V, with the same metrics as the main evaluation:

    Recall@5%FPR, PR-AUC             recomputed on each dataset (no fixed threshold)
    Recall and FPR at the high line   uses the threshold set on Base: is the FPR still about 5%?
    FPR of the two age groups         at the same threshold

The extra x1 and x2 of Variant III and V are dropped before prediction.

Command line (in the project root, after python -m fraud_detection.data.loader --all):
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
    parser = argparse.ArgumentParser(description="Test on months 6-7 of Base and Variant I-V")
    parser.add_argument(
        "--output", type=Path, default=config.FIGURE_DIR.parent / "variants_results.csv"
    )
    args = parser.parse_args()

    table = evaluate_variants()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    save_variant_results(FraudPredictor.load().model_version, table)
    print(f"Saved to {args.output} and to model_metric in the database")


if __name__ == "__main__":
    main()
