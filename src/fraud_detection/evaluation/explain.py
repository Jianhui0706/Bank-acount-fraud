"""Explain the model with SHAP.

    Global importance     mean |SHAP value| of each feature, shown on the model performance page
    Single prediction     top 5 risk reasons, shown on the risk assessment page

Each model uses its own algorithm: LinearExplainer for logistic regression, TreeExplainer for trees.
Units: log-odds for logistic regression and XGBoost, probability for random forest.

To keep the output readable, internal model columns are merged back into the original features:
    one-hot housing_status_BA, housing_status_BB ... -> housing_status
    in single explanations "is missing" features are merged too: prev_address_months_count_is_missing
    -> prev_address_months_count (shown as "Not provided")
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.data.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    MISSING_INDICATOR_SUFFIX,
)
from fraud_detection.model.xgboost_model import EarlyStoppingXGBClassifier
from fraud_detection.preprocessing.features import NEW_FEATURE_LABELS


def source_feature(column: str, merge_indicators: bool) -> str:
    """Internal model column -> merged feature name."""
    for cat in CATEGORICAL_FEATURES:
        if column.startswith(f"{cat}_"):
            return cat
    if merge_indicators and column.endswith(MISSING_INDICATOR_SUFFIX):
        return column[: -len(MISSING_INDICATOR_SUFFIX)]
    if column.startswith("pca"):
        return "pca"
    return column


def feature_label(feature: str) -> str:
    """Readable label of a feature."""
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    if feature in NEW_FEATURE_LABELS:
        return NEW_FEATURE_LABELS[feature]
    if feature.endswith(MISSING_INDICATOR_SUFFIX):
        base = feature[: -len(MISSING_INDICATOR_SUFFIX)]
        return f"{FEATURE_LABELS.get(base, base)} (is missing)"
    if feature == "pca":
        return "PCA components"
    return feature


class ShapExplainer:
    """SHAP values for a fitted pipeline (preprocess + model).

    background is a small sample of raw training data; only logistic regression needs it.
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
            self._positive_class_axis = True  # random forest gives values per class; take "fraud"
        else:
            raise TypeError(f"Unsupported model type: {type(model).__name__}")

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP value of every row and internal column (positive = raises the risk)."""
        transformed = self.preprocess.transform(X)
        values = np.asarray(self._explainer.shap_values(transformed))
        if self._positive_class_axis and values.ndim == 3:
            values = values[..., 1]
        return pd.DataFrame(values, columns=transformed.columns, index=X.index)

    def global_importance(self, X: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
        """Mean |SHAP value|; one-hot columns are merged, "is missing" features stay separate."""
        values = self.shap_values(X)
        grouped = values.T.groupby(lambda c: source_feature(c, merge_indicators=False)).sum().T
        importance = grouped.abs().mean().sort_values(ascending=False)
        table = pd.DataFrame(
            {
                "feature": importance.index,
                "label": [feature_label(f) for f in importance.index],
                "mean_abs_shap": importance.to_numpy(),
            }
        )
        return table.head(top_n) if top_n else table

    def top_reasons(self, X: pd.DataFrame, k: int = 5) -> list[list[dict]]:
        """Top k reasons for each row, from the largest SHAP value down (raises the risk most first)."""
        values = self.shap_values(X)
        merged = values.T.groupby(lambda c: source_feature(c, merge_indicators=True)).sum().T
        # Show values after splitting, cleaning and feature building but before encoding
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
                        "direction": "Raises risk" if contribution > 0 else "Lowers risk",
                    }
                )
            results.append(reasons)
        return results


def _display_value(value):
    if value is None:
        return None
    if isinstance(value, float | np.floating) and np.isnan(value):
        return "Not provided"
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return round(float(value), 4)
    return value
