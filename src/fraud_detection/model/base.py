"""三种模型共用的接口（3.3）。

每个模型文件（logistic_regression.py、random_forest.py、xgboost_model.py）都定义一个 ModelSpec，
写清楚四件事：

    family          用哪种预处理（'linear' 或 'tree'，见 preprocessing/pipeline.py）
    default_params  不调参时用的超参数
    suggest_params  Optuna 怎么搜索超参数（3.3.5 的表）
    make_estimator  用一组超参数造出模型

这样交叉验证、调参、最终训练对三种模型用的是同一套代码，比较才公平（3.3.4）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from sklearn.pipeline import Pipeline

from fraud_detection.preprocessing.features import NEW_FEATURES
from fraud_detection.preprocessing.pipeline import ModelFamily, build_preprocessor

Params = dict[str, Any]


@dataclass(frozen=True)
class ModelSpec:
    name: str  # 代码里用的名字，例如 "xgboost"
    display_name: str  # 页面和报告里显示的名字，例如 "XGBoost"
    family: ModelFamily
    default_params: Params
    suggest_params: Callable[[Any], Params]  # 参数是 optuna.Trial
    make_estimator: Callable[[Params], Any]

    def build_pipeline(
        self,
        params: Params | None = None,
        new_features: Sequence[str] = NEW_FEATURES,
        pca_components: int | None = None,
    ) -> Pipeline:
        """预处理 + 模型，一个 Pipeline。fit 时两部分都只用传进来的训练数据。"""
        merged = {**self.default_params, **(params or {})}
        return Pipeline(
            [
                ("preprocess", build_preprocessor(self.family, new_features, pca_components)),
                ("model", self.make_estimator(merged)),
            ]
        )
