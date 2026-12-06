"""后端设置，全部从环境变量读（docker compose 里设置）。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from fraud_detection import config


@dataclass(frozen=True)
class Settings:
    # 例：postgresql://fraud:fraud@localhost:5432/fraud
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "postgresql://fraud:fraud@localhost:5432/fraud"
        )
    )
    model_dir: Path = field(default_factory=lambda: config.MODEL_DIR)
    # 允许哪些前端地址跨域调用（本机开发时 Vite 跑在 5173）
    cors_origins: list[str] = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    )
