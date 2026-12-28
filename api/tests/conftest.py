"""Shared by the backend tests: a small model trained on fake data + an in-memory database.

The real MySQL reads and writes are tested in test_repository.py.
"""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import count

import pytest
from app.main import create_app
from app.settings import Settings
from fastapi.testclient import TestClient

from fraud_detection.data.synthetic import make_fake_applications
from fraud_detection.inference import FraudPredictor
from fraud_detection.training.data import load_train_test
from fraud_detection.training.train_final import _defaults_as_best_params, train_and_evaluate


class InMemoryStore:
    """Same methods as MySQLPredictionRepository, with the data in a list."""

    def __init__(self):
        self.rows: list[dict] = []
        self._ids = count(1)

    def init_schema(self) -> None:
        pass

    def insert(self, record):
        row = {**record, "id": next(self._ids), "created_at": datetime.now(UTC)}
        self.rows.append(row)
        return row["id"], row["created_at"]

    def recent(self, limit=20, risk_level=None, date_from=None, date_to=None):
        rows = [r for r in self.rows if risk_level is None or r["risk_level"] == risk_level]
        rows = [r for r in rows if date_from is None or r["created_at"].date() >= date_from]
        rows = [r for r in rows if date_to is None or r["created_at"].date() <= date_to]
        return sorted(rows, key=lambda r: r["id"], reverse=True)[:limit]

    def ping(self) -> bool:
        return True


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("models")
    data = load_train_test(df=make_fake_applications(n_rows=12_000, seed=21))
    train_and_evaluate(data, _defaults_as_best_params(), model_dir, verbose=False)
    return model_dir


@pytest.fixture(scope="session")
def predictor(model_dir):
    return FraudPredictor.load(model_dir)


@pytest.fixture()
def store():
    return InMemoryStore()


@pytest.fixture()
def client(predictor, store):
    app = create_app(settings=Settings(), predictor=predictor, store=store)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def application(predictor):
    """One valid application (30 features)."""
    return predictor.sample_application(seed=3)
