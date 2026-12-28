"""后端测试共用：一个在假数据上训练的小模型 + 内存版的数据库。

数据库读写本身另外在 test_repository.py 里连真实的 PostgreSQL 测。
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
    """和 PostgresPredictionRepository 一样的方法，数据存在列表里。"""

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
    """一条合法的申请（30 个特征）。"""
    return predictor.sample_application(seed=3)
