import numpy as np
import pandas as pd
import pytest

from fraud_detection.preprocessing.features import NEW_FEATURES, BusinessFeatureBuilder


def _frame(n=4, **overrides):
    base = {
        "velocity_6h": [600.0] * n,
        "velocity_24h": [300.0] * n,
        "proposed_credit_limit": [1000] * n,
        "income": [0.5] * n,
        "prev_address_months_count": [10.0] * n,
        "current_address_months_count": [20.0] * n,
        "phone_home_valid": [1] * n,
        "phone_mobile_valid": [0] * n,
        "email_is_free": [1] * n,
        "name_email_similarity": [0.25] * n,
        "date_of_birth_distinct_emails_4w": list(range(n)),
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_formulas_from_plan_3_1_3():
    out = BusinessFeatureBuilder().fit_transform(_frame())
    row = out.iloc[0]
    assert row["velocity_ratio"] == pytest.approx(2.0)
    assert row["limit_income_ratio"] == pytest.approx(2000.0)
    assert row["addr_total_months"] == pytest.approx(30.0)
    assert row["phone_valid_count"] == 1
    assert row["email_risk"] == pytest.approx(0.75)


def test_addr_total_months_missing_rules():
    # One missing value counts as 0, both missing = missing (-1 before and NaN after splitting)
    X = _frame(
        prev_address_months_count=[np.nan, -1, 12, np.nan],
        current_address_months_count=[30, 30, np.nan, -1],
    )
    out = BusinessFeatureBuilder(features=("addr_total_months",)).fit_transform(X)
    assert out["addr_total_months"].tolist()[:3] == [30.0, 30.0, 12.0]
    assert np.isnan(out["addr_total_months"].iloc[3])


def test_zero_denominator_gives_nan_not_inf():
    X = _frame(velocity_24h=[0.0, 300.0, 300.0, 300.0])
    out = BusinessFeatureBuilder(features=("velocity_ratio",)).fit_transform(X)
    assert np.isnan(out["velocity_ratio"].iloc[0])
    assert np.isfinite(out["velocity_ratio"].iloc[1:]).all()


def test_dob_email_bins_learned_on_training_data_only():
    train = _frame(n=100, date_of_birth_distinct_emails_4w=list(range(100)))
    builder = BusinessFeatureBuilder(features=("dob_email_bin",), dob_email_n_bins=5).fit(train)
    assert len(builder.dob_email_edges_) == 4
    # New data has another distribution but still uses the edges learned in training
    new = _frame(n=3, date_of_birth_distinct_emails_4w=[0, 50, 1_000])
    bins = builder.transform(new)["dob_email_bin"].tolist()
    assert bins == [0.0, 2.0, 4.0]


def test_choose_subset_of_features_for_ablation():
    out = BusinessFeatureBuilder(features=()).fit_transform(_frame())
    assert not set(NEW_FEATURES) & set(out.columns)
    out = BusinessFeatureBuilder(features=("email_risk",)).fit_transform(_frame())
    assert "email_risk" in out.columns and "velocity_ratio" not in out.columns


def test_unknown_feature_name_raises():
    with pytest.raises(ValueError):
        BusinessFeatureBuilder(features=("pc1",)).fit(_frame())
