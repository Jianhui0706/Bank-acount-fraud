"""Final training, thresholds, test evaluation and saving the model.

Steps:
    1. Read models/best_params.json from tune.py (best hyperparameters and 4-fold scores)
    2. For each model, with its best hyperparameters:
         a. run the 4 folds again to get validation predictions for months 2-5 and set the thresholds
         b. retrain on all of months 0-5
         c. evaluate once on the test months 6-7
    3. Select the model with the best 4-fold mean Recall@5%FPR (never looking at the test set)
    4. For the selected model: SHAP importance, fairness by age group, threshold curve
    5. Write the metrics of the three models to model_version and model_metric in MySQL
    6. Save model.joblib, model_info.json, sample_applications.parquet, shap_background.parquet
       to models/ and the figures to reports/figures/

Command line (in the project root):
    python -m fraud_detection.training.train_final
    python -m fraud_detection.training.train_final --use-defaults   # before tuning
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

N_SAMPLE_APPLICATIONS = 500  # test applications available to /sample
N_SHAP_BACKGROUND = 500  # SHAP background rows (logistic regression)
N_SHAP_IMPORTANCE = 5_000  # test rows used for global importance


def _defaults_as_best_params() -> dict:
    return {
        "models": {name: {"params": {}, "cv_recall_at_5fpr": None} for name in MODELS},
        "best_model": None,
        "selection_rule": "Not tuned: default hyperparameters, best 4-fold mean Recall@5%FPR",
    }


def train_and_evaluate(
    data: TrainTestData,
    best_params: dict,
    model_dir: Path,
    figure_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Run steps 2-6 except the database and return model_info (also written to model_dir)."""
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
            f"  Test (months 6-7): Recall@5%FPR {test['recall_at_5fpr']:.4f}, PR-AUC {test['pr_auc']:.4f}; "
            f"at the high-risk line: recall {at_threshold['recall']:.4f}, FPR {at_threshold['fpr']:.4f}"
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

    # 3. Select the best model by cross-validation, not by the test set
    best_name = max(results, key=lambda r: r["cv"]["recall_at_5fpr"])["name"]
    if best_params.get("best_model") and best_params["best_model"] != best_name:
        say(
            f"Note: tuning selected {best_params['best_model']}, but this run scored highest with "
            f"{best_name}, which is used"
        )
    pipeline, test_scores, thresholds = fitted[best_name]
    say(f"\nSelected model: {MODELS[best_name].display_name} (best 4-fold mean Recall@5%FPR)")

    # 4. SHAP, fairness, threshold curve (all on the test set)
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
        "False positive rate by age group: "
        + ", ".join(f"{g['group']} {g['fpr']:.4f}" for g in fairness["groups"])
        + f", ratio {fairness['fpr_ratio']:.3f}"
    )

    trained_at = datetime.now()
    info = {
        "model_version": f"{best_name}-{trained_at:%Y%m%d-%H%M}",
        "code_version": __version__,
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "best_model": best_name,
        "best_model_display_name": MODELS[best_name].display_name,
        "selection_rule": best_params.get("selection_rule", "Best 4-fold mean Recall@5%FPR"),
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

    # 5. Save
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
    say(f"Saved to {model_dir}")

    if figure_dir is not None:
        _save_figures(info, importance, figure_dir)
        say(f"Figures saved to {figure_dir}")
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
    ax.barh(top["label"], top["mean_abs_shap"], color="#4C78A8")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"SHAP feature importance ({info['best_model_display_name']}, months 6-7)")
    fig.tight_layout()
    fig.savefig(figure_dir / "shap_importance.png", dpi=150)
    plt.close(fig)

    table = pd.DataFrame(
        [
            {
                "Model": m["display_name"],
                "CV Recall@5%FPR": m["cv"]["recall_at_5fpr"],
                "CV PR-AUC": m["cv"]["pr_auc"],
                "Test Recall@5%FPR": m["test"]["recall_at_5fpr"],
                "Test PR-AUC": m["test"]["pr_auc"],
                "Test recall at high-risk line": m["test"]["recall_at_high_threshold"],
                "Test FPR at high-risk line": m["test"]["fpr_at_high_threshold"],
            }
            for m in info["models"]
        ]
    )
    table.to_csv(figure_dir.parent / "model_comparison.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Final training, thresholds, test, saving")
    parser.add_argument("--use-defaults", action="store_true", help="use default hyperparameters")
    parser.add_argument(
        "--sample-frac", type=float, default=None, help="quick trial on part of the data"
    )
    args = parser.parse_args()

    best_params = _defaults_as_best_params() if args.use_defaults else load_best_params()
    data = load_train_test(sample_frac=args.sample_frac)
    info = train_and_evaluate(data, best_params, config.MODEL_DIR, config.FIGURE_DIR)
    if args.sample_frac:
        print("Trial run: results are not written to the database")
    else:
        save_model_results(info)
        print("Metrics written to the database (model_version, model_metric)")


if __name__ == "__main__":
    main()
