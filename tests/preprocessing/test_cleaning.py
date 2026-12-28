import pandas as pd

from fraud_detection.preprocessing.cleaning import Cleaner


def _frame():
    return pd.DataFrame(
        {
            "velocity_6h": [-170.6, -1.9, 0.0, 500.0],
            "credit_risk_score": [-170, -1, 0, 200],
            "device_fraud_count": [0, 0, 0, 0],
        }
    )


def test_velocity_6h_clipped_at_zero():
    out = Cleaner().fit_transform(_frame())
    assert out["velocity_6h"].tolist() == [0.0, 0.0, 0.0, 500.0]


def test_credit_risk_score_negative_values_kept():
    out = Cleaner().fit_transform(_frame())
    assert out["credit_risk_score"].tolist() == [-170, -1, 0, 200]


def test_device_fraud_count_dropped():
    cleaner = Cleaner().fit(_frame())
    out = cleaner.transform(_frame())
    assert "device_fraud_count" not in out.columns
    assert list(out.columns) == list(cleaner.get_feature_names_out())
