"""3.4.3 SHAP 可解释性（工单 16）。

    全局重要性   一批申请上每个特征 |SHAP 值| 的平均，画在模型效果展示页上（用户故事 6）
    单笔解释     每一笔预测的前 5 个风险原因，显示在顾客风险评估页上（用户故事 2）

三种模型用各自对应的 SHAP 算法：逻辑回归用 LinearExplainer，随机森林和 XGBoost 用 TreeExplainer。
SHAP 值的单位：逻辑回归和 XGBoost 是 log-odds，随机森林是概率；同一个模型内可以直接比大小。

为了让柜员和主管看得懂，模型内部的列会合并回原来的特征：
    独热编码的 housing_status_BA、housing_status_BB … → housing_status
    单笔解释里「是否缺失」特征也并回原特征，例如 prev_address_months_count_is_missing
    → prev_address_months_count（显示为「没填」）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.data.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS_ZH,
    MISSING_INDICATOR_SUFFIX,
)
from fraud_detection.model.xgboost_model import EarlyStoppingXGBClassifier
from fraud_detection.preprocessing.features import NEW_FEATURE_LABELS_ZH


def source_feature(column: str, merge_indicators: bool) -> str:
    """模型内部的列名 → 合并后的特征名。"""
    for cat in CATEGORICAL_FEATURES:
        if column.startswith(f"{cat}_"):
            return cat
    if merge_indicators and column.endswith(MISSING_INDICATOR_SUFFIX):
        return column[: -len(MISSING_INDICATOR_SUFFIX)]
    if column.startswith("pca"):
        return "pca"
    return column


def feature_label(feature: str) -> str:
    """特征的中文说明。"""
    if feature in FEATURE_LABELS_ZH:
        return FEATURE_LABELS_ZH[feature]
    if feature in NEW_FEATURE_LABELS_ZH:
        return NEW_FEATURE_LABELS_ZH[feature]
    if feature.endswith(MISSING_INDICATOR_SUFFIX):
        base = feature[: -len(MISSING_INDICATOR_SUFFIX)]
        return f"{FEATURE_LABELS_ZH.get(base, base)}（是否没填）"
    if feature == "pca":
        return "PCA 主成分"
    return feature


class ShapExplainer:
    """给一个训练好的 Pipeline（preprocess + model）算 SHAP 值。

    background 是一小批原始训练数据（30 个特征），逻辑回归要用它当参照；树模型不需要。
    """

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame):
        import shap

        self.preprocess = pipeline.named_steps["preprocess"]
        model = pipeline.named_steps["model"]
        if isinstance(model, LogisticRegression):
            self._explainer = shap.LinearExplainer(model, self.preprocess.transform(background))
            self._positive_class_axis = False
        elif isinstance(model, EarlyStoppingXGBClassifier):
            self._explainer = shap.TreeExplainer(model.model_)
            self._positive_class_axis = False
        elif isinstance(model, RandomForestClassifier):
            self._explainer = shap.TreeExplainer(model)
            self._positive_class_axis = True  # 随机森林按类别给出 SHAP 值，取「欺诈」这一类
        else:
            raise TypeError(f"不支持的模型类型：{type(model).__name__}")

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """每一行、每个模型内部列的 SHAP 值（正数 = 让风险升高）。"""
        transformed = self.preprocess.transform(X)
        values = np.asarray(self._explainer.shap_values(transformed))
        if self._positive_class_axis and values.ndim == 3:
            values = values[..., 1]
        return pd.DataFrame(values, columns=transformed.columns, index=X.index)

    def global_importance(self, X: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
        """平均 |SHAP 值|，独热编码的列合并回原特征，「是否缺失」特征单独列出。"""
        values = self.shap_values(X)
        grouped = values.T.groupby(lambda c: source_feature(c, merge_indicators=False)).sum().T
        importance = grouped.abs().mean().sort_values(ascending=False)
        table = pd.DataFrame(
            {
                "feature": importance.index,
                "label_zh": [feature_label(f) for f in importance.index],
                "mean_abs_shap": importance.to_numpy(),
            }
        )
        return table.head(top_n) if top_n else table

    def top_reasons(self, X: pd.DataFrame, k: int = 5) -> list[list[dict]]:
        """每一行的前 k 个原因：按 SHAP 值从大到小（最让风险升高的排前面）。"""
        values = self.shap_values(X)
        merged = values.T.groupby(lambda c: source_feature(c, merge_indicators=True)).sum().T
        # 用拆分、清洗、构造新特征之后（编码之前）的值来显示，缺失的显示「没填」
        readable = Pipeline(self.preprocess.steps[:-1]).transform(X)

        results = []
        for idx in X.index:
            row = merged.loc[idx].sort_values(ascending=False).head(k)
            reasons = []
            for feature, contribution in row.items():
                value = readable.at[idx, feature] if feature in readable.columns else None
                reasons.append(
                    {
                        "feature": feature,
                        "label": feature_label(feature),
                        "value": _display_value(value),
                        "shap": float(contribution),
                        "direction": "升高风险" if contribution > 0 else "降低风险",
                    }
                )
            results.append(reasons)
        return results


def _display_value(value):
    if value is None:
        return None
    if isinstance(value, float | np.floating) and np.isnan(value):
        return "没填"
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return round(float(value), 4)
    return value
