"""Split missing values: each of the 6 features that use negatives for missing becomes two.

    original feature      real values only; negative placeholders become NaN
    <feature>_is_missing  0 / 1, where 1 means the item was not provided

Example, prev_address_months_count:

    raw value   value after split   is missing
    24          24             0
    0           0              0
    -1          NaN                 1

This step is the same for all models. What happens to the NaN depends on the model (pipeline.py).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from fraud_detection.data.schema import NEGATIVE_AS_MISSING, missing_indicator_name
from fraud_detection.preprocessing._utils import require_columns


class MissingValueSplitter(TransformerMixin, BaseEstimator):
    """Negative -> NaN, plus one 0 / 1 "is missing" feature per column.

    Values that are already NaN (an optional item left blank by the teller) also count as missing.
    """

    def __init__(self, columns: Sequence[str] = tuple(NEGATIVE_AS_MISSING)):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        require_columns(X, self.columns)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        require_columns(X, self.columns)
        X = X.copy()
        for col in self.columns:
            values = pd.to_numeric(X[col], errors="coerce").astype("float64")
            is_missing = values.isna() | (values < 0)
            X[col] = values.mask(is_missing)
            X[missing_indicator_name(col)] = is_missing.astype("int8")
        return X

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")
        indicators = [missing_indicator_name(c) for c in self.columns]
        return np.asarray([*self.feature_names_in_, *indicators], dtype=object)
