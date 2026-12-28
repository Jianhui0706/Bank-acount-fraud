"""Ingest, preprocess and curate the data, then load it into the MySQL star schema.

Command line (in the project root, with MySQL running: docker compose up -d --wait db):
    python -m fraud_detection.database.load             # first load
    python -m fraud_detection.database.load --replace   # empty the fact table and load again

The steps reuse the code of the model pipeline (preprocessing/), so there is one set of rules.
dob_email_bin is left out: its bin edges must be learned from training data at modelling time.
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
# The 5 new features that only need values from the same row
ROW_FEATURES: tuple[str, ...] = tuple(f for f in NEW_FEATURES if f != "dob_email_bin")
# Integer columns with missing values: pandas turns them into floats, so convert them back
NULLABLE_INTEGERS: tuple[str, ...] = (
    "bank_months_count",
    "prev_address_months_count",
    "current_address_months_count",
    "device_distinct_emails_8w",
    "addr_total_months",
)


def check_landing(df: pd.DataFrame, expected_rows: int | None = BASE_ROWS) -> None:
    """Landing check: stop if the row count, column names, types or values are not as expected."""
    problems = []
    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"{len(df):,} rows, expected {expected_rows:,}")
    if list(df.columns) != BASE_COLUMNS:
        problems.append(
            f"wrong column names or order: {sorted(set(df.columns) ^ set(BASE_COLUMNS))}"
        )
    else:
        for col in BASE_COLUMNS:
            if col in CATEGORICAL_FEATURES:
                unknown = set(df[col].unique()) - set(CATEGORY_VALUES[col])
                if unknown:
                    problems.append(f"{col} has unknown values: {unknown}")
            elif not pd.api.types.is_numeric_dtype(df[col]):
                problems.append(f"{col} should be numeric, got {df[col].dtype}")
        if df.isna().any().any():
            problems.append("the raw data should not contain empty values")
    if problems:
        raise ValueError("Landing check failed: " + "; ".join(problems))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocessing: negative -> NaN plus an "is missing" flag, and velocity_6h capped at 0.

    device_fraud_count stays in the database and is only dropped at modelling time.
    """
    return Cleaner(drop=()).fit_transform(MissingValueSplitter().fit_transform(df))


def curate(df: pd.DataFrame) -> pd.DataFrame:
    """Curation: add the 5 new features to the preprocessed data."""
    return BusinessFeatureBuilder(features=ROW_FEATURES).fit_transform(clean(df))


def to_fact_table(df: pd.DataFrame) -> pd.DataFrame:
    """Shape the data like fact_application: categories become ids, application_id = row number."""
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
    """Load everything with one LOAD DATA LOCAL INFILE, much faster than row-by-row INSERTs."""
    create_tables(database_url)
    with (
        tempfile.TemporaryDirectory() as tmp,
        closing(connect(database_url, local_infile=True)) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("SELECT EXISTS (SELECT 1 FROM fact_application)")
        if cur.fetchone()[0]:
            if not replace:
                raise RuntimeError(
                    "fact_application already has data; add --replace to load it again"
                )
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
            raise RuntimeError(f"MySQL gave warnings while loading, rolled back: {warnings[:3]}")
        # After reloading fewer rows, old predictions must not point to applications that are gone
        cur.execute(
            "UPDATE predictions p LEFT JOIN fact_application f USING (application_id) "
            "SET p.application_id = NULL "
            "WHERE p.application_id IS NOT NULL AND f.application_id IS NULL"
        )
        conn.commit()


def verify(fact: pd.DataFrame, database_url: str | None = None) -> pd.DataFrame:
    """Check after loading: row count, and the sum and null count of every column must match."""
    columns = [c for c in fact.columns if c != "application_id"]
    selects = ", ".join(f"SUM({c}), SUM({c} IS NULL)" for c in columns)
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*), {selects} FROM fact_application")
        n_rows, *values = cur.fetchone()
    table = pd.DataFrame(
        {
            "column": columns,
            "sum_before": [float(fact[c].sum()) for c in columns],
            "sum_in_db": [float(v) for v in values[0::2]],
            "nulls_before": [int(fact[c].isna().sum()) for c in columns],
            "nulls_in_db": [int(v) for v in values[1::2]],
        }
    )
    difference = (table["sum_before"] - table["sum_in_db"]).abs()
    sums_match = difference <= 1e-9 * table["sum_before"].abs().clip(lower=1)
    table["match"] = sums_match & (table["nulls_before"] == table["nulls_in_db"])
    if n_rows != len(fact) or not table["match"].all():
        bad = table.loc[~table["match"], "column"].tolist()
        raise RuntimeError(
            f"Check failed: {n_rows:,} rows in the database, expected {len(fact):,}; columns that differ: {bad}"
        )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Base into the MySQL star schema")
    parser.add_argument("--replace", action="store_true", help="empty the fact table first")
    args = parser.parse_args()

    started = time.perf_counter()
    df = load_dataset("Base")
    check_landing(df)
    print(f"Landing check passed: {len(df):,} rows x {df.shape[1]} columns")
    fact = to_fact_table(df)
    print(f"Preprocessing and curation done: {fact.shape[1]} columns")
    load_fact_table(fact, replace=args.replace)
    verify(fact)
    print(
        f"Loaded fact_application: {len(fact):,} rows, {int(fact[TARGET].sum()):,} fraud. "
        f"Sums and null counts match for every column ({time.perf_counter() - started:.0f} s)"
    )


if __name__ == "__main__":
    main()
