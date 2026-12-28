import time

import pytest
from app.main import create_app
from app.settings import Settings
from fastapi.testclient import TestClient

from fraud_detection.data.schema import RAW_FEATURES, TELLER_OPTIONAL_FEATURES


def _predict(client, application, channel="Branch"):
    return client.post("/predict", json={"channel": channel, "features": application})


# ---------- /health ----------


def test_health(client, predictor):
    body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "model_version": predictor.model_version,
        "database": True,
    }


def test_without_model_endpoints_return_503(tmp_path, store):
    app = create_app(settings=Settings(model_dir=tmp_path), store=store)
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.get("/model/info").status_code == 503
        assert c.get("/sample").status_code == 503


# ---------- /predict ----------


def test_predict_returns_risk_result_and_writes_database(client, store, application):
    response = _predict(client, application)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["decision"] in {"Approve", "Manual review", "Decline for now"}
    assert len(body["top_reasons"]) == 5
    assert body["channel"] == "Branch"
    # Every prediction is written to the database
    assert len(store.rows) == 1
    assert store.rows[0]["id"] == body["id"]
    assert set(store.rows[0]["features"]) == set(RAW_FEATURES)


def test_online_channel_uses_same_endpoint(client, application):
    # The online account-opening system calls the same endpoint
    assert _predict(client, application, channel="Online").json()["channel"] == "Online"


def test_optional_teller_fields_can_be_blank(client, application):
    for field in TELLER_OPTIONAL_FEATURES:
        application[field] = None
    assert _predict(client, application).status_code == 200


def test_responds_within_two_seconds(client, application):
    # The result must appear within 2 seconds
    _predict(client, application)  # first call warms up
    started = time.perf_counter()
    assert _predict(client, application).status_code == 200
    assert time.perf_counter() - started < 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("income", 1.5),  # income is a quantile between 0 and 1
        ("customer_age", 120),
        ("housing_status", "ZZ"),  # not one of the 7 values
        ("email_is_free", 2),  # only 0 or 1
        ("name_email_similarity", -0.1),
        ("velocity_24h", "fast"),
    ],
)
def test_invalid_values_rejected(client, application, field, value):
    application[field] = value
    assert _predict(client, application).status_code == 422


def test_missing_required_field_rejected(client, application):
    del application["income"]
    assert _predict(client, application).status_code == 422


def test_unknown_field_and_channel_rejected(client, application):
    assert _predict(client, {**application, "x1": 0.5}).status_code == 422
    assert _predict(client, application, channel="Phone").status_code == 422


# ---------- /predictions ----------


def test_predictions_newest_first_with_limit(client, application):
    ids = [_predict(client, application).json()["id"] for _ in range(3)]
    body = client.get("/predictions", params={"limit": 2}).json()
    assert [r["id"] for r in body] == ids[::-1][:2]
    assert set(body[0]) == {
        "id",
        "created_at",
        "channel",
        "model_version",
        "fraud_probability",
        "risk_level",
        "decision",
    }


def test_predictions_filter_by_risk_level(client, application):
    level = _predict(client, application).json()["risk_level"]
    body = client.get("/predictions", params={"risk_level": level}).json()
    assert body and all(r["risk_level"] == level for r in body)
    assert client.get("/predictions", params={"risk_level": "Extreme"}).status_code == 422


def test_predictions_filter_by_date(client, application):
    _predict(client, application)
    assert client.get("/predictions", params={"date_to": "2000-01-01"}).json() == []
    assert client.get("/predictions", params={"date_from": "2000-01-01"}).json()


# ---------- /model/info and /sample ----------


def test_model_info_has_what_the_performance_page_needs(client):
    info = client.get("/model/info").json()
    assert len(info["models"]) == 3
    for key in ("thresholds", "threshold_curve", "shap_importance", "fairness", "model_version"):
        assert key in info


def test_sample_is_a_valid_application(client):
    sample = client.get("/sample", params={"seed": 1}).json()["features"]
    assert set(sample) == set(RAW_FEATURES)
    assert _predict(client, sample).status_code == 200


def test_system_values_from_the_database_can_be_null(client, application):
    # Applications read from MySQL use null instead of -1 for missing values
    application["session_length_in_minutes"] = None
    application["device_distinct_emails_8w"] = None
    assert _predict(client, application).status_code == 200
