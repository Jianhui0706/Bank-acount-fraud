"""SQL reads and writes of the predictions table on a real MySQL.

Needs a reachable test database, for example the one from docker compose:
    TEST_DATABASE_URL=mysql://fraud:fraud@127.0.0.1:3306/fraud_test pytest api/tests
Skipped without TEST_DATABASE_URL. The tests empty the table: never point to useful data.
"""

from __future__ import annotations

import json
import os
from contextlib import closing
from datetime import timedelta

import pytest
from app.db.repository import MySQLPredictionRepository

from fraud_detection.database import connect

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL is not set")


def _execute(sql, params=None):
    with closing(connect(DATABASE_URL)) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        conn.commit()
        return cur.fetchall()


@pytest.fixture()
def repo():
    repo = MySQLPredictionRepository(DATABASE_URL)
    repo.init_schema()
    _execute("DELETE FROM predictions")
    return repo


def _record(level="Low", channel="Branch"):
    return {
        "channel": channel,
        "model_version": "test",
        "features": {"income": 0.3, "bank_months_count": None, "housing_status": "BC"},
        "fraud_probability": 0.123456789,
        "risk_level": level,
        "decision": {"Low": "Approve", "Medium": "Manual review", "High": "Decline for now"}[level],
        "top_reasons": [{"feature": "income", "shap": 0.1}],
    }


def test_init_schema_is_idempotent(repo):
    repo.init_schema()  # CREATE TABLE IF NOT EXISTS: running it again raises no error
    assert repo.ping()


def test_insert_returns_id_and_time(repo):
    first_id, created_at = repo.insert(_record())
    second_id, _ = repo.insert(_record())
    assert second_id == first_id + 1  # AUTO_INCREMENT
    assert created_at.tzinfo is not None  # returned with the UTC time zone


def test_json_and_numeric_round_trip(repo):
    pid, _ = repo.insert(_record())
    [(features, reasons, prob)] = _execute(
        "SELECT features, top_reasons, fraud_probability FROM predictions WHERE id = %s", (pid,)
    )
    assert json.loads(features) == {
        "income": 0.3,
        "bank_months_count": None,
        "housing_status": "BC",
    }
    assert json.loads(reasons) == [{"feature": "income", "shap": 0.1}]
    assert float(prob) == 0.12346  # DECIMAL(6,5) keeps 5 decimals
    # JSON content can be queried
    assert _execute(
        "SELECT COUNT(*) FROM predictions WHERE features->>'$.housing_status' = 'BC'"
    ) == ((1,),)


def test_recent_newest_first_and_limit(repo):
    ids = [repo.insert(_record())[0] for _ in range(5)]
    rows = repo.recent(limit=3)
    assert [r["id"] for r in rows] == ids[::-1][:3]
    assert isinstance(rows[0]["fraud_probability"], float)


def test_recent_filters(repo):
    repo.insert(_record("Low"))
    high_id, created_at = repo.insert(_record("High", channel="Online"))
    assert [r["id"] for r in repo.recent(risk_level="High")] == [high_id]
    # Use the date stored by the database (its time zone), not the local date.today()
    today = created_at.date()
    assert len(repo.recent(date_from=today, date_to=today)) == 2
    assert repo.recent(date_to=today - timedelta(days=2)) == []
    assert repo.recent(date_from=today + timedelta(days=2)) == []
