"""Connect to MySQL and create the tables. The address comes from DATABASE_URL."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pymysql

from fraud_detection import config

SQL_DIR = Path(__file__).parent / "sql"


def connect(database_url: str | None = None, **kwargs) -> pymysql.Connection:
    """Example database_url: mysql://fraud:fraud@localhost:3306/bank_fraud"""
    url = urlsplit(database_url or config.DATABASE_URL)
    if url.scheme != "mysql":
        raise ValueError(f"DATABASE_URL must start with mysql://, got {url.scheme}://")
    options = {
        "host": url.hostname,
        "port": url.port or 3306,
        "user": unquote(url.username or ""),
        "password": unquote(url.password or ""),
        "database": url.path.lstrip("/"),
        "charset": "utf8mb4",
        "connect_timeout": 5,
        "init_command": "SET time_zone = '+00:00'",  # all times are stored in UTC
    }
    return pymysql.connect(**{**options, **kwargs})


def _statements(sql: str) -> list[str]:
    """Drop comment lines and split on semicolons (never put a semicolon in a column comment)."""
    lines = [line for line in sql.splitlines() if not line.lstrip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def create_tables(database_url: str | None = None) -> None:
    """Create all tables and fill the dimension tables; skip whatever already exists."""
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        # MySQL raises a note for every table that already exists; hide them
        cur.execute("SET sql_notes = 0")
        for path in sorted(SQL_DIR.glob("*.sql")):
            for statement in _statements(path.read_text(encoding="utf-8")):
                cur.execute(statement)
        conn.commit()
