"""Read from the star schema. The model, the dashboard and the future AI chat all read here."""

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
    """Run one query and return a DataFrame. It runs in a read-only transaction."""
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute("START TRANSACTION READ ONLY")
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])


def load_applications(split: str | None = None, database_url: str | None = None) -> pd.DataFrame:
    """Read applications with the column names of Base.csv, in the original row order.

    split   'train' (months 0-5), 'test' (months 6-7), or nothing for all rows
    Unlike Base.csv, missing values are NaN instead of negative, and velocity_6h is capped at 0.
    """
    numeric = [f for f in RAW_FEATURES if f not in CATEGORICAL_FEATURES]
    # Fetch category ids and map them to text here: faster than sending text for 1,000,000 rows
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
            "fact_application is empty, run python -m fraud_detection.database.load first"
        )
    df[numeric] = df[numeric].apply(pd.to_numeric)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[f"{col}_id"].map(dict(enumerate(CATEGORY_VALUES[col], start=1)))
    return df.rename(columns={"month_id": MONTH})[BASE_COLUMNS]
