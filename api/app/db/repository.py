"""Read and write the predictions table in plain SQL (tables: fraud_detection/database/sql/).

INSERT   one record for every prediction
SELECT   recent records, filtered by date and risk level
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
    """The only methods the backend relies on; tests replace them with an in-memory version."""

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
            "created_at": created_at.replace(tzinfo=None),  # DATETIME has no time zone, store UTC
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
            # date_to is included: search up to midnight of the next day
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
