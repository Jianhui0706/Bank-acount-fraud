"""Loading and reading on a real MySQL.

    TEST_DATABASE_URL=mysql://fraud:fraud@127.0.0.1:3306/fraud_test pytest tests/database
Skipped without TEST_DATABASE_URL. The tests empty the tables: never point to useful data.
"""

import json
import os
from contextlib import closing

import pandas as pd
import pymysql
import pytest

from fraud_detection import config
from fraud_detection.data.loader import split_features_target
from fraud_detection.data.schema import BASE_COLUMNS
from fraud_detection.database import connect, create_tables
from fraud_detection.database.load import load_fact_table, to_fact_table, verify
from fraud_detection.database.queries import load_applications, read_sql
from fraud_detection.database.results import save_model_results, save_variant_results
from fraud_detection.preprocessing.pipeline import build_preprocessor

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")


@pytest.fixture(scope="module")
def loaded(fake_df):
    create_tables(URL)
    with closing(connect(URL)) as conn, conn.cursor() as cur:
        for table in ("predictions", "model_metric", "model_version"):
            cur.execute(f"DELETE FROM {table}")
        conn.commit()
    fact = to_fact_table(fake_df)
    load_fact_table(fact, URL, replace=True)
    return fact


def test_every_column_matches_after_loading(loaded):
    assert verify(loaded, URL)["match"].all()


def test_refuses_to_overwrite_without_replace(loaded):
    with pytest.raises(RuntimeError, match="--replace"):
        load_fact_table(loaded, URL)


def test_model_input_is_identical_to_reading_the_csv(loaded, fake_df):
    from_db = load_applications(database_url=URL)
    assert list(from_db.columns) == BASE_COLUMNS
    X_csv, y_csv, month_csv = split_features_target(fake_df)
    X_db, y_db, month_db = split_features_target(from_db)
    assert y_db.tolist() == y_csv.tolist() and month_db.tolist() == month_csv.tolist()
    for family in ("linear", "tree"):
        expected = build_preprocessor(family).fit_transform(X_csv)
        actual = build_preprocessor(family).fit_transform(X_db)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=0, atol=0)


def test_split_filter(loaded):
    assert set(load_applications("train", URL)["month"]) == set(config.TRAIN_MONTHS)
    assert set(load_applications("test", URL)["month"]) == set(config.TEST_MONTHS)


def test_read_sql_cannot_write(loaded):
    with pytest.raises(pymysql.Error):
        read_sql("DELETE FROM fact_application", database_url=URL)


def test_model_and_variant_results(loaded, trained_model_dir):
    info = json.loads((trained_model_dir / config.INFO_FILE).read_text())
    save_model_results(info, URL)
    versions = read_sql("SELECT * FROM model_version", database_url=URL)
    assert len(versions) == 3
    assert versions.loc[versions["is_best"] == 1, "model_version"].tolist() == [
        info["model_version"]
    ]
    counts = read_sql(
        "SELECT stage, COUNT(*) AS n FROM model_metric GROUP BY stage", database_url=URL
    )
    assert dict(zip(counts["stage"], counts["n"], strict=True)) == {"cv": 15, "test": 3}

    row = {
        "dataset": "Variant I",
        "recall_at_5fpr": 0.5,
        "pr_auc": 0.1,
        "recall_at_base_threshold": 0.5,
        "fpr_at_base_threshold": 0.05,
        "fpr_age_<50": 0.04,
        "fpr_age_≥50": float("nan"),
    }
    for _ in range(2):  # running twice adds no extra row
        save_variant_results(info["model_version"], pd.DataFrame([row]), URL)
    saved = read_sql("SELECT * FROM model_metric WHERE dataset <> 'Base'", database_url=URL)
    assert len(saved) == 1 and pd.isna(saved.loc[0, "fpr_age_50_plus"])
