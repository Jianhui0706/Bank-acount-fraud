"""3.2.1 缺失值拆分：6 个用负数表示缺失的特征，每个拆成两个特征。

    原特征          只留真实数值，原来用负数顶替的地方改成 NaN
    <特征>_is_missing   0 / 1，1 表示这一项没填

以 prev_address_months_count 为例：

    原始值      拆分后的数值    是否缺失
    24          24             0
    0           0              0
    -1（没填）   NaN            1

这一步对三种模型完全一样。拆完之后数值里剩下的 NaN 怎么办，按模型不同（见 pipeline.py）。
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
    """负数 → NaN，并为每个特征加一个 0 / 1 的「是否缺失」特征。

    已经是 NaN 的值（比如柜员把选填项留空）也算缺失。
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
