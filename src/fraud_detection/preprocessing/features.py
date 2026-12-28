"""New features, based on differences between fraud and genuine customers.

    New feature          Calculation                                           Idea
    velocity_ratio       velocity_6h / velocity_24h                            fraud often comes in bursts
    limit_income_ratio   proposed_credit_limit / income                        limit does not fit the income
    addr_total_months    months at previous + current address;                 short stays may be riskier
                         one missing value counts as 0, both missing = missing
    phone_valid_count    phone_home_valid + phone_mobile_valid                 no valid phone, maybe fake details
    email_risk           email_is_free x (1 - name_email_similarity)           free email that does not match the name
    dob_email_bin        date_of_birth_distinct_emails_4w in bins              emails sharing a birth date

The 6 "is missing" features are not here; missing.py already creates them.
These are ideas to be tested: use the features parameter to leave out any that do not help.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from fraud_detection.preprocessing._utils import require_columns

NEW_FEATURES: tuple[str, ...] = (
    "velocity_ratio",
    "limit_income_ratio",
    "addr_total_months",
    "phone_valid_count",
    "email_risk",
    "dob_email_bin",
)

# Readable labels, used in the risk reasons and SHAP charts
NEW_FEATURE_LABELS: dict[str, str] = {
    "velocity_ratio": "6-hour / 24-hour application rate",
    "limit_income_ratio": "Credit limit / income",
    "addr_total_months": "Total months at both addresses",
    "phone_valid_count": "Number of valid phones",
    "email_risk": "Free email not matching name",
    "dob_email_bin": "Emails with same birth date (binned)",
}

# Raw features needed by each new feature
_INPUTS: dict[str, tuple[str, ...]] = {
    "velocity_ratio": ("velocity_6h", "velocity_24h"),
    "limit_income_ratio": ("proposed_credit_limit", "income"),
    "addr_total_months": ("prev_address_months_count", "current_address_months_count"),
    "phone_valid_count": ("phone_home_valid", "phone_mobile_valid"),
    "email_risk": ("email_is_free", "name_email_similarity"),
    "dob_email_bin": ("date_of_birth_distinct_emails_4w",),
}


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """NaN when the denominator is 0 or missing, so no infinities appear."""
    num = numerator.astype("float64")
    den = denominator.astype("float64")
    return (num / den).where(den > 0)


def _non_negative(s: pd.Series) -> pd.Series:
    """Treat negatives as missing, so the result is the same with or without the splitting step."""
    s = s.astype("float64")
    return s.where(s >= 0)


class BusinessFeatureBuilder(TransformerMixin, BaseEstimator):
    """Append the new features listed in features.

    The bin edges of dob_email_bin are quantiles learned in fit and only applied in transform,
    so each fold uses its training months only and never sees the validation month.
    """

    def __init__(self, features: Sequence[str] = NEW_FEATURES, dob_email_n_bins: int = 5):
        self.features = features
        self.dob_email_n_bins = dob_email_n_bins

    def _required_inputs(self) -> list[str]:
        unknown = [f for f in self.features if f not in _INPUTS]
        if unknown:
            raise ValueError(f"Unknown new features: {unknown}, choose from {list(NEW_FEATURES)}")
        return sorted({col for f in self.features for col in _INPUTS[f]})

    def fit(self, X: pd.DataFrame, y=None):
        require_columns(X, self._required_inputs())
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.dob_email_edges_ = np.array([])
        if "dob_email_bin" in self.features:
            values = X["date_of_birth_distinct_emails_4w"].astype("float64").dropna()
            inner_quantiles = np.linspace(0, 1, self.dob_email_n_bins + 1)[1:-1]
            self.dob_email_edges_ = np.unique(np.quantile(values, inner_quantiles))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        require_columns(X, self._required_inputs())
        X = X.copy()
        for name in self.features:
            X[name] = getattr(self, f"_{name}")(X)
        return X

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")
        return np.asarray([*self.feature_names_in_, *self.features], dtype=object)

    # ---------- One method per new feature ----------
    @staticmethod
    def _velocity_ratio(X: pd.DataFrame) -> pd.Series:
        return _safe_divide(X["velocity_6h"], X["velocity_24h"])

    @staticmethod
    def _limit_income_ratio(X: pd.DataFrame) -> pd.Series:
        return _safe_divide(X["proposed_credit_limit"], X["income"])

    @staticmethod
    def _addr_total_months(X: pd.DataFrame) -> pd.Series:
        prev = _non_negative(X["prev_address_months_count"])
        curr = _non_negative(X["current_address_months_count"])
        total = prev.fillna(0) + curr.fillna(0)
        return total.mask(prev.isna() & curr.isna())

    @staticmethod
    def _phone_valid_count(X: pd.DataFrame) -> pd.Series:
        return (X["phone_home_valid"] + X["phone_mobile_valid"]).astype("int8")

    @staticmethod
    def _email_risk(X: pd.DataFrame) -> pd.Series:
        return X["email_is_free"].astype("float64") * (1 - X["name_email_similarity"])

    def _dob_email_bin(self, X: pd.DataFrame) -> pd.Series:
        values = X["date_of_birth_distinct_emails_4w"].astype("float64")
        bins = np.digitize(values, self.dob_email_edges_).astype("float64")
        return pd.Series(bins, index=X.index).where(values.notna())
