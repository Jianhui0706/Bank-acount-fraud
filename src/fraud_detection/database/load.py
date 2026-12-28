"""数据接入、清洗、整理，然后载入 MySQL 星型模型（报告 2.2–2.5）。

命令行（在项目根目录，MySQL 要先启动：docker compose up -d db）：
    python -m fraud_detection.database.load             # 第一次载入
    python -m fraud_detection.database.load --replace   # 清空事实表后重新载入

清洗和整理用的就是模型 Pipeline 里的同一份代码（preprocessing/），不会出现两套规则。
dob_email_bin 不在这里做：它的分箱边界要从训练数据里学（报告 2.4），留在建模时做。
"""

from __future__ import annotations

import argparse
import tempfile
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

from fraud_detection.data.loader import load_dataset
from fraud_detection.data.schema import (
    BASE_COLUMNS,
    CATEGORICAL_FEATURES,
    CATEGORY_VALUES,
    MONTH,
    NEGATIVE_AS_MISSING,
    RAW_FEATURES,
    TARGET,
    missing_indicator_name,
)
from fraud_detection.database.connection import connect, create_tables
from fraud_detection.preprocessing.cleaning import Cleaner
from fraud_detection.preprocessing.features import NEW_FEATURES, BusinessFeatureBuilder
from fraud_detection.preprocessing.missing import MissingValueSplitter

BASE_ROWS = 1_000_000
# 只靠同一行就能算出来的 5 个新特征
ROW_FEATURES: tuple[str, ...] = tuple(f for f in NEW_FEATURES if f != "dob_email_bin")
# 有缺失（NaN）的整数列：pandas 会变成小数，写进 INT 列之前换回整数
NULLABLE_INTEGERS: tuple[str, ...] = (
    "bank_months_count",
    "prev_address_months_count",
    "current_address_months_count",
    "device_distinct_emails_8w",
    "addr_total_months",
)


def check_landing(df: pd.DataFrame, expected_rows: int | None = BASE_ROWS) -> None:
    """落地检查（报告 2.2）：行数、列名、类型、取值对不上就停下来。"""
    problems = []
    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"行数是 {len(df):,}，应该是 {expected_rows:,}")
    if list(df.columns) != BASE_COLUMNS:
        problems.append(f"列名或顺序不对：{sorted(set(df.columns) ^ set(BASE_COLUMNS))}")
    else:
        for col in BASE_COLUMNS:
            if col in CATEGORICAL_FEATURES:
                unknown = set(df[col].unique()) - set(CATEGORY_VALUES[col])
                if unknown:
                    problems.append(f"{col} 有没见过的取值：{unknown}")
            elif not pd.api.types.is_numeric_dtype(df[col]):
                problems.append(f"{col} 应该是数字，现在是 {df[col].dtype}")
        if df.isna().any().any():
            problems.append("原始数据里不应该有空值")
    if problems:
        raise ValueError("落地检查没通过：" + "；".join(problems))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """数据清洗（报告 2.3）：负数缺失 → NaN 并加「是否缺失」，velocity_6h 截断到 0。

    device_fraud_count 保留在数据库里，建模时才去掉。
    """
    return Cleaner(drop=()).fit_transform(MissingValueSplitter().fit_transform(df))


def curate(df: pd.DataFrame) -> pd.DataFrame:
    """数据整理（报告 2.4）：在清洗后的数据上加 5 个新特征。"""
    return BusinessFeatureBuilder(features=ROW_FEATURES).fit_transform(clean(df))


def to_fact_table(df: pd.DataFrame) -> pd.DataFrame:
    """整理成 fact_application 的样子：类别换成维度表的 id，application_id 从 1 开始按原始行号编。"""
    fact = curate(df)
    for col in CATEGORICAL_FEATURES:
        ids = {value: i for i, value in enumerate(CATEGORY_VALUES[col], start=1)}
        fact[f"{col}_id"] = fact[col].map(ids)
    fact["month_id"] = fact[MONTH]
    for col in NULLABLE_INTEGERS:
        fact[col] = fact[col].astype("Int64")
    fact.insert(0, "application_id", range(1, len(fact) + 1))
    numeric = [f for f in RAW_FEATURES if f not in CATEGORICAL_FEATURES]
    return fact[
        [
            "application_id",
            TARGET,
            "month_id",
            *[f"{c}_id" for c in CATEGORICAL_FEATURES],
            *numeric,
            *[missing_indicator_name(c) for c in NEGATIVE_AS_MISSING],
            *ROW_FEATURES,
        ]
    ]


def load_fact_table(
    fact: pd.DataFrame, database_url: str | None = None, replace: bool = False
) -> None:
    """用 LOAD DATA LOCAL INFILE 一次载入，比逐行 INSERT 快很多。"""
    create_tables(database_url)
    with (
        tempfile.TemporaryDirectory() as tmp,
        closing(connect(database_url, local_infile=True)) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("SELECT EXISTS (SELECT 1 FROM fact_application)")
        if cur.fetchone()[0]:
            if not replace:
                raise RuntimeError("fact_application 里已经有数据；要重新载入请加 --replace")
            cur.execute("SET foreign_key_checks = 0")
            cur.execute("TRUNCATE TABLE fact_application")
            cur.execute("SET foreign_key_checks = 1")

        path = Path(tmp) / "fact_application.csv"
        fact.to_csv(path, index=False, na_rep="\\N", lineterminator="\n")
        cur.execute(
            f"LOAD DATA LOCAL INFILE %s INTO TABLE fact_application "
            f"FIELDS TERMINATED BY ',' LINES TERMINATED BY '\\n' IGNORE 1 LINES "
            f"({', '.join(fact.columns)})",
            (str(path),),
        )
        cur.execute("SHOW WARNINGS")
        warnings = cur.fetchall()
        if warnings:
            conn.rollback()
            raise RuntimeError(f"载入时 MySQL 有警告，已回滚：{warnings[:3]}")
        # 重新载入的数据变少时，旧的预测记录不能指向已经不存在的申请
        cur.execute(
            "UPDATE predictions p LEFT JOIN fact_application f USING (application_id) "
            "SET p.application_id = NULL "
            "WHERE p.application_id IS NOT NULL AND f.application_id IS NULL"
        )
        conn.commit()


def verify(fact: pd.DataFrame, database_url: str | None = None) -> pd.DataFrame:
    """载入后核对：行数、欺诈数、每一列的合计和空值数，数据库和内存里要一样。"""
    columns = [c for c in fact.columns if c != "application_id"]
    selects = ", ".join(f"SUM({c}), SUM({c} IS NULL)" for c in columns)
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*), {selects} FROM fact_application")
        n_rows, *values = cur.fetchone()
    table = pd.DataFrame(
        {
            "列": columns,
            "合计（载入前）": [float(fact[c].sum()) for c in columns],
            "合计（数据库）": [float(v) for v in values[0::2]],
            "空值（载入前）": [int(fact[c].isna().sum()) for c in columns],
            "空值（数据库）": [int(v) for v in values[1::2]],
        }
    )
    difference = (table["合计（载入前）"] - table["合计（数据库）"]).abs()
    sums_match = difference <= 1e-9 * table["合计（载入前）"].abs().clip(lower=1)
    table["一致"] = sums_match & (table["空值（载入前）"] == table["空值（数据库）"])
    if n_rows != len(fact) or not table["一致"].all():
        bad = table.loc[~table["一致"], "列"].tolist()
        raise RuntimeError(
            f"核对没通过：数据库 {n_rows:,} 行，应为 {len(fact):,}；不一致的列 {bad}"
        )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="把 Base 清洗、整理后载入 MySQL 星型模型")
    parser.add_argument("--replace", action="store_true", help="清空事实表后重新载入")
    args = parser.parse_args()

    started = time.perf_counter()
    df = load_dataset("Base")
    check_landing(df)
    print(f"落地检查通过：{len(df):,} 行 × {df.shape[1]} 列")
    fact = to_fact_table(df)
    print(f"清洗、整理完成：{fact.shape[1]} 列")
    load_fact_table(fact, replace=args.replace)
    verify(fact)
    print(
        f"已载入 fact_application：{len(fact):,} 行，欺诈 {int(fact[TARGET].sum()):,} 条，"
        f"每一列的合计和空值数都核对一致（共 {time.perf_counter() - started:.0f} 秒）"
    )


if __name__ == "__main__":
    main()
