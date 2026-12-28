import numpy as np
import pandas as pd

from fraud_detection.data.schema import NEGATIVE_AS_MISSING
from fraud_detection.preprocessing.missing import MissingValueSplitter


def _frame(**overrides):
    """All 6 features have normal values; tests change the columns they need."""
    base = {col: [5.0, 5.0, 5.0] for col in NEGATIVE_AS_MISSING}
    base.update(overrides)
    return pd.DataFrame(base)


def test_example_table_from_plan_3_2_1():
    # Example: 24 -> 24/0, 0 -> 0/0, -1 -> NaN/1
    X = _frame(prev_address_months_count=[24, 0, -1])
    out = MissingValueSplitter().fit_transform(X)
    assert out["prev_address_months_count"].tolist()[:2] == [24.0, 0.0]
    assert np.isnan(out["prev_address_months_count"].iloc[2])
    assert out["prev_address_months_count_is_missing"].tolist() == [0, 0, 1]


def test_intended_balcon_amount_any_negative_is_missing():
    X = _frame(intended_balcon_amount=[-15.53, -0.000004, 47.2])
    out = MissingValueSplitter().fit_transform(X)
    assert out["intended_balcon_amount_is_missing"].tolist() == [1, 1, 0]
    assert out["intended_balcon_amount"].isna().tolist() == [True, True, False]


def test_blank_input_counts_as_missing():
    # Optional items left blank by the teller arrive as NaN and also count as missing
    X = _frame(bank_months_count=[np.nan, 3, -1])
    out = MissingValueSplitter().fit_transform(X)
    assert out["bank_months_count_is_missing"].tolist() == [1, 0, 1]


def test_adds_one_indicator_per_feature_and_keeps_other_columns():
    X = _frame().assign(credit_risk_score=[-5, 10, 20])
    splitter = MissingValueSplitter().fit(X)
    out = splitter.transform(X)
    assert out.shape[1] == X.shape[1] + 6
    assert list(out.columns) == list(splitter.get_feature_names_out())
    # Other features are untouched, including credit_risk_score with its valid negatives
    assert out["credit_risk_score"].tolist() == [-5, 10, 20]


def test_does_not_modify_input():
    X = _frame(prev_address_months_count=[-1, 2, 3])
    MissingValueSplitter().fit_transform(X)
    assert X["prev_address_months_count"].tolist() == [-1, 2, 3]
