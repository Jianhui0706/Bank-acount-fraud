"""Backend settings, all from environment variables (set in docker compose)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from fraud_detection import config


@dataclass(frozen=True)
class Settings:
    # Example: mysql://fraud:fraud@127.0.0.1:3306/bank_fraud
    database_url: str = field(default_factory=lambda: config.DATABASE_URL)
    model_dir: Path = field(default_factory=lambda: config.MODEL_DIR)
    # Frontend addresses allowed to call the API (Vite runs on 5173 in development)
    cors_origins: list[str] = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    )
