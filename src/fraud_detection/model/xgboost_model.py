"""3.3.3 XGBoost。

文件不叫 xgboost.py，免得和 xgboost 库重名。

原理：很多棵比较浅的树一棵接一棵地长，每棵新树专门修正前面所有树还没预测对的部分
（沿着损失函数的梯度方向）；用学习率、正则和早停防止学过头。
为什么选它：表格数据上通常效果最好；能直接处理缺失值；scale_pos_weight 专门应对 1.10% 的不平衡。

    不平衡处理   scale_pos_weight（默认 = 训练数据里 正常条数 ÷ 欺诈条数）
    早停         从传进来的训练数据里按标签分层随机留出 10% 盯着 PR-AUC，
                 连续 early_stopping_rounds 轮没有提升就停。只用训练数据，不看验证月份。
    要调的超参数  学习率、最大深度、子采样比例、列采样比例、正负样本权重、早停轮数
    预处理       直接读 NaN + 序号编码（family="tree"）
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from fraud_detection.config import RANDOM_STATE
from fraud_detection.model.base import ModelSpec, Params


class EarlyStoppingXGBClassifier(ClassifierMixin, BaseEstimator):
    """包了一层的 XGBClassifier：fit 时自己从训练数据里留出早停用的数据。

    这样它可以直接放进 sklearn Pipeline，交叉验证、调参、最终训练都不用单独处理早停。
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        scale_pos_weight: float | str = "balanced",
        early_stopping_rounds: int = 50,
        max_rounds: int = 2000,
        early_stopping_fraction: float = 0.1,
        n_jobs: int = -1,
        random_state: int = RANDOM_STATE,
    ):
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.max_rounds = max_rounds
        self.early_stopping_fraction = early_stopping_fraction
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X,
            y,
            test_size=self.early_stopping_fraction,
            stratify=y,
            random_state=self.random_state,
        )
        if self.scale_pos_weight == "balanced":
            self.scale_pos_weight_ = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
        else:
            self.scale_pos_weight_ = float(self.scale_pos_weight)

        self.model_ = XGBClassifier(
            n_estimators=self.max_rounds,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=self.scale_pos_weight_,
            early_stopping_rounds=self.early_stopping_rounds,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.model_.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
        self.best_iteration_ = int(self.model_.best_iteration)
        self.classes_ = np.array([0, 1])
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X)  # 早停后自动只用到最好的那一轮

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


DEFAULT_PARAMS: Params = {
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": "balanced",
    "early_stopping_rounds": 50,
}


def suggest_params(trial) -> Params:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 100.0, log=True),
        "early_stopping_rounds": trial.suggest_int("early_stopping_rounds", 20, 100, step=10),
    }


def make_estimator(params: Params) -> EarlyStoppingXGBClassifier:
    return EarlyStoppingXGBClassifier(**params)


SPEC = ModelSpec(
    name="xgboost",
    display_name="XGBoost",
    family="tree",
    default_params=DEFAULT_PARAMS,
    suggest_params=suggest_params,
    make_estimator=make_estimator,
)
