"""predictions 表的 SQL 读写，连真实的 PostgreSQL 测（工单 21、22）。

需要一个能连上的测试数据库，例如用 docker compose 起来的那个：
    TEST_DATABASE_URL=postgresql://fraud:fraud@localhost:5432/fraud pytest api/tests
没设置 TEST_DATABASE_URL 时跳过。测试会清空 predictions 表，不要指向有用数据的库。
"""

from __future__ import annotations

import os
from datetime import timedelta

import psycopg
import pytest
from app.db.repository import PostgresPredictionRepository

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="没有设置 TEST_DATABASE_URL")


@pytest.fixture()
def repo():
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS predictions")
    repo = PostgresPredictionRepository(DATABASE_URL)
    repo.init_schema()
    return repo


def _record(level="低", channel="柜台"):
    return {
        "channel": channel,
        "model_version": "test",
        "features": {"income": 0.3, "bank_months_count": None, "housing_status": "BC"},
        "fraud_probability": 0.123456789,
        "risk_level": level,
        "decision": {"低": "通过", "中": "转人工复核", "高": "暂不通过"}[level],
        "top_reasons": [{"feature": "income", "shap": 0.1}],
    }


def test_init_schema_is_idempotent(repo):
    repo.init_schema()  # CREATE TABLE IF NOT EXISTS，再跑一次不报错
    assert repo.ping()


def test_insert_returns_id_and_time(repo):
    first_id, created_at = repo.insert(_record())
    second_id, _ = repo.insert(_record())
    assert second_id == first_id + 1  # BIGSERIAL 自动加 1
    assert created_at.tzinfo is not None  # TIMESTAMPTZ 带时区


def test_jsonb_and_numeric_round_trip(repo):
    pid, _ = repo.insert(_record())
    with psycopg.connect(DATABASE_URL) as conn:
        features, reasons, prob = conn.execute(
            "SELECT features, top_reasons, fraud_probability FROM predictions WHERE id = %s",
            (pid,),
        ).fetchone()
    assert features == {"income": 0.3, "bank_months_count": None, "housing_status": "BC"}
    assert reasons == [{"feature": "income", "shap": 0.1}]
    assert float(prob) == 0.12346  # NUMERIC(6,5) 保留 5 位小数
    # JSONB 可以按里面的内容查询
    with psycopg.connect(DATABASE_URL) as conn:
        n = conn.execute(
            "SELECT count(*) FROM predictions WHERE features->>'housing_status' = 'BC'"
        ).fetchone()[0]
    assert n == 1


def test_recent_newest_first_and_limit(repo):
    ids = [repo.insert(_record())[0] for _ in range(5)]
    rows = repo.recent(limit=3)
    assert [r["id"] for r in rows] == ids[::-1][:3]
    assert isinstance(rows[0]["fraud_probability"], float)


def test_recent_filters(repo):
    repo.insert(_record("低"))
    high_id, created_at = repo.insert(_record("高", channel="线上"))
    assert [r["id"] for r in repo.recent(risk_level="高")] == [high_id]
    # 用数据库自己记录的日期（和数据库的时区一致），不用本机的 date.today()
    today = created_at.date()
    assert len(repo.recent(date_from=today, date_to=today)) == 2
    assert repo.recent(date_to=today - timedelta(days=2)) == []
    assert repo.recent(date_from=today + timedelta(days=2)) == []
