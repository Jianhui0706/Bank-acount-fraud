"""predictions 表的读写，全部是手写 SQL（计划书 2.4）。

INSERT   每做一次预测，写入一条记录
SELECT   查询最近的评估记录，可按日期、风险等级筛选
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA_SQL = (Path(__file__).parent / "schema.sql").read_text()

INSERT_SQL = """
INSERT INTO predictions
    (channel, model_version, features, fraud_probability, risk_level, decision, top_reasons)
VALUES
    (%(channel)s, %(model_version)s, %(features)s, %(fraud_probability)s,
     %(risk_level)s, %(decision)s, %(top_reasons)s)
RETURNING id, created_at;
"""

SELECT_RECENT_SQL = """
SELECT id, created_at, channel, model_version, fraud_probability, risk_level, decision
FROM predictions
WHERE (%(risk_level)s::text IS NULL OR risk_level = %(risk_level)s)
  AND (%(date_from)s::timestamptz IS NULL OR created_at >= %(date_from)s)
  AND (%(date_to)s::timestamptz IS NULL OR created_at < %(date_to)s)
ORDER BY created_at DESC, id DESC
LIMIT %(limit)s;
"""


class PredictionStore(Protocol):
    """后端只依赖这几个方法；测试里可以换成内存版本。"""

    def init_schema(self) -> None: ...

    def insert(self, record: dict[str, Any]) -> tuple[int, datetime]: ...

    def recent(
        self,
        limit: int = 20,
        risk_level: str | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> list[dict[str, Any]]: ...

    def ping(self) -> bool: ...


class PostgresPredictionRepository:
    def __init__(self, database_url: str):
        self.database_url = database_url

    def _connect(self):
        return psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=5)

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(SCHEMA_SQL)

    def insert(self, record: dict[str, Any]) -> tuple[int, datetime]:
        params = {
            **record,
            "features": Jsonb(record["features"]),
            "top_reasons": Jsonb(record["top_reasons"]),
        }
        with self._connect() as conn:
            row = conn.execute(INSERT_SQL, params).fetchone()
        return row["id"], row["created_at"]

    def recent(
        self,
        limit: int = 20,
        risk_level: str | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> list[dict[str, Any]]:
        params = {
            "limit": limit,
            "risk_level": risk_level,
            "date_from": date_from,
            # date_to 当天也算在内：查到第二天 0 点之前
            "date_to": date_to + timedelta(days=1) if date_to else None,
        }
        with self._connect() as conn:
            rows = conn.execute(SELECT_RECENT_SQL, params).fetchall()
        for row in rows:
            row["fraud_probability"] = float(row["fraud_probability"])
        return rows

    def ping(self) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1")
            return True
        except psycopg.Error:
            return False
