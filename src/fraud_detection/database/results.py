"""把模型版本和指标写进 model_version、model_metric（报告 2.6）。"""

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
    """同一次训练的三种模型共用时间戳：xgboost-20261228-1830、random_forest-20261228-1830。"""
    timestamp = info["model_version"].removeprefix(f"{info['best_model']}-")
    return f"{model_name}-{timestamp}"


def _number(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def save_model_results(info: dict, database_url: str | None = None) -> None:
    """写入一次训练的结果：三种模型的版本、4 折和测试集指标。info 是 train_and_evaluate 的返回值。"""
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
        # 公平性只对选出来的模型算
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
    """写入同一个模型在另外 5 个数据集上的指标。table 是 evaluate_variants 的返回值。

    Base 那一行在 save_model_results 里已经写过，这里跳过；重复运行会覆盖旧的结果。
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
