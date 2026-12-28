"""3.1.1 / 3.1.2 的另外三步清洗：

credit_risk_score    负值是本来就可以为负的风险分，保留原值（这里什么都不做）
velocity_6h          有 44 个负值，速度不该为负，截断到 0
device_fraud_count   100 万行全是 0，没有任何信息，删除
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
    """把 clip_at_zero 里的特征截断到 0，删掉 drop 里的常数特征。"""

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
