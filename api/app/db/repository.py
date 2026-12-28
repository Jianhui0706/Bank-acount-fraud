"""predictions 表的读写，全部是手写 SQL（报告 2.5）。建表语句在 fraud_detection/database/sql/。

INSERT   每做一次预测，写入一条记录
SELECT   查询最近的评估记录，可按日期、风险等级筛选
"""

from __future__ import annotations

import json
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

import pymysql
from pymysql.cursors import DictCursor

from fraud_detection.database import connect, create_tables

INSERT_SQL = """
INSERT INTO predictions
    (created_at, channel, model_version, features, fraud_probability,
     risk_level, decision, top_reasons)
VALUES
    (%(created_at)s, %(channel)s, %(model_version)s, %(features)s, %(fraud_probability)s,
     %(risk_level)s, %(decision)s, %(top_reasons)s)
"""

SELECT_RECENT_SQL = """
SELECT id, created_at, channel, model_version, fraud_probability, risk_level, decision
FROM predictions
WHERE (%(risk_level)s IS NULL OR risk_level = %(risk_level)s)
  AND (%(date_from)s IS NULL OR created_at >= %(date_from)s)
  AND (%(date_to)s IS NULL OR created_at < %(date_to)s)
ORDER BY created_at DESC, id DESC
LIMIT %(limit)s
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


class MySQLPredictionRepository:
    def __init__(self, database_url: str):
        self.database_url = database_url

    def _connect(self):
        return closing(connect(self.database_url, cursorclass=DictCursor))

    def init_schema(self) -> None:
        create_tables(self.database_url)

    def insert(self, record: dict[str, Any]) -> tuple[int, datetime]:
        created_at = datetime.now(UTC)
        params = {
            **record,
            "created_at": created_at.replace(tzinfo=None),  # DATETIME 不带时区，统一存 UTC
            "features": json.dumps(record["features"], ensure_ascii=False),
            "top_reasons": json.dumps(record["top_reasons"], ensure_ascii=False),
        }
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(INSERT_SQL, params)
            conn.commit()
            return cur.lastrowid, created_at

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
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(SELECT_RECENT_SQL, params)
            rows = list(cur.fetchall())
        for row in rows:
            row["created_at"] = row["created_at"].replace(tzinfo=UTC)
            row["fraud_probability"] = float(row["fraud_probability"])
        return rows

    def ping(self) -> bool:
        try:
            with self._connect() as conn:
                conn.ping(reconnect=False)
            return True
        except pymysql.Error:
            return False
