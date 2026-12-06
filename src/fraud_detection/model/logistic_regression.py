"""3.3.1 逻辑回归（线性模型，基线）。

原理：给每个特征一个权重，把「特征 × 权重」加起来，再用 sigmoid 压成 0 到 1 之间的概率。
为什么选它：简单、训练快、每个权重都能解释；复杂模型必须明显比它好才值得用。
也是「加 PCA / 不加 PCA」对比实验用的模型（3.1.3）。

    不平衡处理   class_weight="balanced"
    要调的超参数  正则强度 C（正则类型固定为 L2）
    求解器       lbfgs
    预处理       中位数占位 + 标准化 + 独热编码（family="linear"）

为什么不调 L1（2026-12-06 Leo 定）：L1 只能用 saga 求解器，在 66 万行、加了类别权重的数据上
100 轮要 79 秒还不收敛；L2 用 lbfgs 一折 6 秒就收敛（按真实结构造的 100 万条数据上实测）。
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from fraud_detection.config import RANDOM_STATE
from fraud_detection.model.base import ModelSpec, Params

DEFAULT_PARAMS: Params = {
    "C": 1.0,
    "max_iter": 500,
}


def suggest_params(trial) -> Params:
    return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}


def make_estimator(params: Params) -> LogisticRegression:
    # scikit-learn 1.8 起不再写 penalty="l2"，默认 l1_ratio=0 就是 L2
    return LogisticRegression(
        C=params["C"],
        solver="lbfgs",
        class_weight="balanced",
        max_iter=params["max_iter"],
        random_state=RANDOM_STATE,
    )


SPEC = ModelSpec(
    name="logistic_regression",
    display_name="逻辑回归",
    family="linear",
    default_params=DEFAULT_PARAMS,
    suggest_params=suggest_params,
    make_estimator=make_estimator,
)
