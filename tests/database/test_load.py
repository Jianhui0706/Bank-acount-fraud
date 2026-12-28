"""Preprocessing and curation (no database needed)."""

import pytest

from fraud_detection.data.schema import CATEGORY_VALUES
from fraud_detection.database.connection import SQL_DIR, _statements, connect
from fraud_detection.database.load import check_landing, to_fact_table


def test_landing_check(fake_df):
    check_landing(fake_df, expected_rows=len(fake_df))
    with pytest.raises(ValueError, match="rows"):
        check_landing(fake_df)
    with pytest.raises(ValueError, match="column names"):
        check_landing(fake_df.drop(columns="income"), expected_rows=None)
    with pytest.raises(ValueError, match="unknown values"):
        check_landing(fake_df.assign(source="PHONE"), expected_rows=None)


def test_fact_table_cleaning(fake_df):
    fact = to_fact_table(fake_df)
    assert len(fact) == len(fake_df)
    assert fact["application_id"].tolist() == list(range(1, len(fake_df) + 1))
    # Negative placeholder -> empty, with the "is missing" flag set
    was_missing = fake_df["intended_balcon_amount"] < 0
    assert (fact["intended_balcon_amount"].isna() == was_missing).all()
    assert (fact["intended_balcon_amount_is_missing"] == was_missing).all()
    # Negative credit risk scores are kept, velocity_6h is capped at 0
    assert fact["credit_risk_score"].equals(fake_df["credit_risk_score"])
    assert fact["velocity_6h"].min() == 0
    assert "dob_email_bin" not in fact  # its bins are learned from training data


def test_fact_columns_match_star_schema(fake_df):
    fact = to_fact_table(fake_df)
    [ddl] = [
        s
        for s in _statements((SQL_DIR / "01_star_schema.sql").read_text(encoding="utf-8"))
        if "TABLE IF NOT EXISTS fact_application" in s
    ]
    columns = [line.split()[0] for line in ddl.splitlines()[1:] if "NULL" in line]
    assert columns and set(columns) == set(fact.columns)


def test_dimension_ids_follow_category_values():
    sql = (SQL_DIR / "01_star_schema.sql").read_text(encoding="utf-8")
    for feature, values in CATEGORY_VALUES.items():
        rows = ", ".join(f"({i}, '{v}')" for i, v in enumerate(values, start=1))
        assert f"INSERT IGNORE INTO dim_{feature} " in sql
        assert f"VALUES {rows};" in sql


def test_only_mysql_urls():
    with pytest.raises(ValueError, match="mysql://"):
        connect("postgresql://fraud:fraud@localhost:5432/fraud")
