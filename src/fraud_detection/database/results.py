"""Write model versions and metrics to model_version and model_metric."""

from __future__ import annotations

import json
from contextlib import closing
from datetime import datetime

import pandas as pd

from fraud_detection.database.connection import connect, create_tables

VERSION_SQL = """
INSERT INTO model_version
  (model_version, model_name, display_name, is_best, trained_at, params,
   medium_threshold, high_threshold)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""
METRIC_SQL = """
INSERT INTO model_metric
  (model_version, dataset, stage, fold, recall_at_5fpr, pr_auc,
   recall_at_high_threshold, fpr_at_high_threshold, fpr_age_under_50, fpr_age_50_plus)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def _version(info: dict, model_name: str) -> str:
    """The three models of one run share a timestamp: xgboost-20261228-1830, random_forest-..."""
    timestamp = info["model_version"].removeprefix(f"{info['best_model']}-")
    return f"{model_name}-{timestamp}"


def _number(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def save_model_results(info: dict, database_url: str | None = None) -> None:
    """Store one training run: versions, fold and test metrics. info comes from train_and_evaluate."""
    ages = {g["group"]: _number(g["fpr"]) for g in info["fairness"]["groups"]}
    versions, metrics = [], []
    for m in info["models"]:
        version = _version(info, m["name"])
        is_best = m["name"] == info["best_model"]
        versions.append(
            (
                version,
                m["name"],
                m["display_name"],
                int(is_best),
                datetime.fromisoformat(info["trained_at"]),
                json.dumps(m["params"], ensure_ascii=False),
                m["thresholds"]["medium"],
                m["thresholds"]["high"],
            )
        )
        empty = (None, None, None, None)
        for f in m["cv"]["folds"]:
            metrics.append(
                (version, "Base", "cv", f["fold"], f["recall_at_5fpr"], f["pr_auc"], *empty)
            )
        cv, test = m["cv"], m["test"]
        metrics.append((version, "Base", "cv", 0, cv["recall_at_5fpr"], cv["pr_auc"], *empty))
        # Fairness is only computed for the selected model
        age_fprs = (ages["<50"], ages["≥50"]) if is_best else (None, None)
        metrics.append(
            (
                version,
                "Base",
                "test",
                0,
                test["recall_at_5fpr"],
                test["pr_auc"],
                test["recall_at_high_threshold"],
                test["fpr_at_high_threshold"],
                *age_fprs,
            )
        )
    create_tables(database_url)
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        cur.executemany(VERSION_SQL, versions)
        cur.executemany(METRIC_SQL, metrics)
        conn.commit()


def save_variant_results(
    model_version: str, table: pd.DataFrame, database_url: str | None = None
) -> None:
    """Store the metrics of the same model on the other 5 datasets (from evaluate_variants).

    The Base row was already written by save_model_results. Running again replaces old results.
    """
    rows = [
        (
            model_version,
            r["dataset"],
            "test",
            0,
            r["recall_at_5fpr"],
            r["pr_auc"],
            _number(r["recall_at_base_threshold"]),
            _number(r["fpr_at_base_threshold"]),
            _number(r["fpr_age_<50"]),
            _number(r["fpr_age_≥50"]),
        )
        for r in table.to_dict(orient="records")
        if r["dataset"] != "Base"
    ]
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM model_metric WHERE model_version = %s AND dataset <> 'Base'",
            (model_version,),
        )
        cur.executemany(METRIC_SQL, rows)
        conn.commit()
