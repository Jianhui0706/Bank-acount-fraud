import pytest

from fraud_detection.data.schema import RAW_FEATURES, TELLER_OPTIONAL_FEATURES
from fraud_detection.inference import FraudPredictor, to_frame


@pytest.fixture(scope="module")
def predictor(trained_model_dir):
    return FraudPredictor.load(trained_model_dir)


def test_predict_one(predictor):
    application = predictor.sample_application(seed=0)
    assert set(application) == set(RAW_FEATURES)
    result = predictor.predict_one(application)
    assert 0 <= result.fraud_probability <= 1
    assert result.risk_level in {"Low", "Medium", "High"}
    assert result.decision in {"Approve", "Manual review", "Decline for now"}
    assert len(result.top_reasons) == 5


def test_blank_optional_fields_count_as_missing(predictor):
    application = predictor.sample_application(seed=1)
    for field in TELLER_OPTIONAL_FEATURES:
        application[field] = None
    result = predictor.predict_one(application)
    assert 0 <= result.fraud_probability <= 1


def test_missing_feature_raises(predictor):
    application = predictor.sample_application(seed=2)
    del application["income"]
    with pytest.raises(KeyError):
        predictor.predict_one(application)


def test_to_frame_orders_columns():
    row = {f: 1 for f in reversed(RAW_FEATURES)}
    assert list(to_frame(row).columns) == RAW_FEATURES


def test_missing_model_dir_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_final"):
        FraudPredictor.load(tmp_path)
