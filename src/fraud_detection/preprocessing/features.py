"""3.1.3 新特征：从欺诈和正常客户的对比里找到的线索。

    新特征               计算方式                                              线索
    velocity_ratio       velocity_6h ÷ velocity_24h                           欺诈申请常常在短时间内集中出现
    limit_income_ratio   proposed_credit_limit ÷ income                       申请额度和收入不匹配
    addr_total_months    前一地址 + 当前地址居住月数；                          居住时间短的客户风险可能更高
                         缺失的一项按 0 算，两项都缺失才记为缺失
    phone_valid_count    phone_home_valid + phone_mobile_valid                留的电话都无效，可能是假信息
    email_risk           email_is_free × (1 − name_email_similarity)          免费邮箱且邮箱名和姓名对不上
    dob_email_bin        date_of_birth_distinct_emails_4w 分箱                同一生日关联很多邮箱，可能是盗用身份

6 个「是否缺失」特征不在这里，它们在 missing.py 里已经做好了。
这些都是「待验证」的线索：交叉验证里没有提升的，就从 features 参数里去掉（#09）。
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

# 中文说明，用于页面上的风险原因和 SHAP 图
NEW_FEATURE_LABELS_ZH: dict[str, str] = {
    "velocity_ratio": "6 小时 / 24 小时申请量之比",
    "limit_income_ratio": "申请额度 / 收入",
    "addr_total_months": "前后两个地址共居住月数",
    "phone_valid_count": "有效电话个数",
    "email_risk": "免费邮箱且邮箱名和姓名对不上的程度",
    "dob_email_bin": "同一生日关联邮箱数（分箱）",
}

# 每个新特征要用到的原始特征
_INPUTS: dict[str, tuple[str, ...]] = {
    "velocity_ratio": ("velocity_6h", "velocity_24h"),
    "limit_income_ratio": ("proposed_credit_limit", "income"),
    "addr_total_months": ("prev_address_months_count", "current_address_months_count"),
    "phone_valid_count": ("phone_home_valid", "phone_mobile_valid"),
    "email_risk": ("email_is_free", "name_email_similarity"),
    "dob_email_bin": ("date_of_birth_distinct_emails_4w",),
}


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """分母为 0 或缺失时结果记为 NaN，不产生无穷大。"""
    num = numerator.astype("float64")
    den = denominator.astype("float64")
    return (num / den).where(den > 0)


def _non_negative(s: pd.Series) -> pd.Series:
    """负数当缺失（这样不管有没有先做缺失值拆分，结果都一样）。"""
    s = s.astype("float64")
    return s.where(s >= 0)


class BusinessFeatureBuilder(TransformerMixin, BaseEstimator):
    """在数据后面追加 features 里列出的新特征。

    dob_email_bin 的分箱边界用训练数据的分位数来定（fit 时学，transform 时只用），
    所以每一折都只看训练月份，不会偷看验证月份。
    """

    def __init__(self, features: Sequence[str] = NEW_FEATURES, dob_email_n_bins: int = 5):
        self.features = features
        self.dob_email_n_bins = dob_email_n_bins

    def _required_inputs(self) -> list[str]:
        unknown = [f for f in self.features if f not in _INPUTS]
        if unknown:
            raise ValueError(f"不认识的新特征：{unknown}，可选：{list(NEW_FEATURES)}")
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

    # ---------- 每个新特征一个方法 ----------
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
