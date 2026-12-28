"""The other cleaning rules:

credit_risk_score    negative values are valid scores and stay as they are (nothing to do here)
velocity_6h          44 negative values; a speed cannot be negative, so capped at 0
device_fraud_count   0 in all 1,000,000 rows, carries no information, dropped
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from fraud_detection.data.schema import CLIP_AT_ZERO, CONSTANT_FEATURES
from fraud_detection.preprocessing._utils import require_columns


class Cleaner(TransformerMixin, BaseEstimator):
    """Cap the clip_at_zero features at 0 and drop the constant features in drop."""

    def __init__(
        self,
        clip_at_zero: Sequence[str] = (CLIP_AT_ZERO,),
        drop: Sequence[str] = tuple(CONSTANT_FEATURES),
    ):
        self.clip_at_zero = clip_at_zero
        self.drop = drop

    def fit(self, X: pd.DataFrame, y=None):
        require_columns(X, [*self.clip_at_zero, *self.drop])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        require_columns(X, [*self.clip_at_zero, *self.drop])
        X = X.drop(columns=list(self.drop))
        for col in self.clip_at_zero:
            X[col] = X[col].clip(lower=0)
        return X

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")
        return np.asarray([c for c in self.feature_names_in_ if c not in self.drop], dtype=object)
