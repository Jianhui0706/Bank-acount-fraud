"""从星型模型取数。模型、看板和以后的 AI 对话框都从这里读，用同一个口径。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing

import pandas as pd

from fraud_detection.data.schema import (
    BASE_COLUMNS,
    CATEGORICAL_FEATURES,
    CATEGORY_VALUES,
    MONTH,
    RAW_FEATURES,
    TARGET,
)
from fraud_detection.database.connection import connect


def read_sql(
    sql: str, params: Sequence | None = None, database_url: str | None = None
) -> pd.DataFrame:
    """运行一条查询，返回 DataFrame。在只读事务里运行，写不了数据。"""
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute("START TRANSACTION READ ONLY")
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])


def load_applications(split: str | None = None, database_url: str | None = None) -> pd.DataFrame:
    """读出申请，列名和 Base.csv 一样（30 个特征 + fraud_bool + month），按原始顺序排好。

    split   'train'（0–5 月）、'test'（6–7 月），不传就是全部
    和 Base.csv 的区别：缺失的地方是 NaN，不是负数；velocity_6h 已经截断到 0。
    """
    numeric = [f for f in RAW_FEATURES if f not in CATEGORICAL_FEATURES]
    # 类别只取 id，在这边换回文字，比 100 万行都传文字快
    columns = [TARGET, "month_id", *numeric, *[f"{c}_id" for c in CATEGORICAL_FEATURES]]
    df = read_sql(
        f"SELECT {', '.join('f.' + c for c in columns)} "
        "FROM fact_application f JOIN dim_month m USING (month_id) "
        + ("WHERE m.split = %s " if split else "")
        + "ORDER BY f.application_id",
        [split] if split else None,
        database_url,
    )
    if df.empty:
        raise RuntimeError(
            "fact_application 是空的，请先运行 python -m fraud_detection.database.load"
        )
    df[numeric] = df[numeric].apply(pd.to_numeric)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[f"{col}_id"].map(dict(enumerate(CATEGORY_VALUES[col], start=1)))
    return df.rename(columns={"month_id": MONTH})[BASE_COLUMNS]
