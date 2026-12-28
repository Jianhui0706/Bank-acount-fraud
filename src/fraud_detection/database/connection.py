"""连接 MySQL 和建表。地址从环境变量 DATABASE_URL 读。"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pymysql

from fraud_detection import config

SQL_DIR = Path(__file__).parent / "sql"


def connect(database_url: str | None = None, **kwargs) -> pymysql.Connection:
    """database_url 例：mysql://fraud:fraud@localhost:3306/bank_fraud"""
    url = urlsplit(database_url or config.DATABASE_URL)
    if url.scheme != "mysql":
        raise ValueError(f"DATABASE_URL 要以 mysql:// 开头，现在是 {url.scheme}://")
    options = {
        "host": url.hostname,
        "port": url.port or 3306,
        "user": unquote(url.username or ""),
        "password": unquote(url.password or ""),
        "database": url.path.lstrip("/"),
        "charset": "utf8mb4",
        "connect_timeout": 5,
        "init_command": "SET time_zone = '+00:00'",  # 时间统一存 UTC
    }
    return pymysql.connect(**{**options, **kwargs})


def _statements(sql: str) -> list[str]:
    """去掉整行注释，按分号切成一条一条（列注释里不要写分号）。"""
    lines = [line for line in sql.splitlines() if not line.lstrip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def create_tables(database_url: str | None = None) -> None:
    """建好全部的表和维度表内容；已经有的跳过。"""
    with closing(connect(database_url)) as conn, conn.cursor() as cur:
        # 表已存在时 MySQL 每张表给一条提示，不需要显示
        cur.execute("SET sql_notes = 0")
        for path in sorted(SQL_DIR.glob("*.sql")):
            for statement in _statements(path.read_text(encoding="utf-8")):
                cur.execute(statement)
        conn.commit()
