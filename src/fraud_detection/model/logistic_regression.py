"""3.3.1 逻辑回归（线性模型，基线）。

原理：给每个特征一个权重，把「特征 × 权重」加起来，再用 sigmoid 压成 0 到 1 之间的概率。
为什么选它：简单、训练快、每个权重都能解释；复杂模型必须明显比它好才值得用。
也是「加 PCA / 不加 PCA」对比实验用的模型（3.1.3）。

    不平衡处理   class_weight="balanced"
    要调的超参数  正则强度 C、正则类型（L1 / L2）
    预处理       中位数占位 + 标准化 + 独热编码（family="linear"）
    求解器       L2 用 lbfgs（快），L1 只能用 saga（在 66 万行、加了类别权重的数据上收敛很慢）
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from fraud_detection.config import RANDOM_STATE
from fraud_detection.model.base import ModelSpec, Params

# scikit-learn 1.8 起用 l1_ratio 表示正则类型：0 = L2，1 = L1
_L1_RATIO = {"l2": 0.0, "l1": 1.0}

# Optuna 在哪些正则类型里选（3.3.5）
PENALTIES: tuple[str, ...] = ("l1", "l2")

DEFAULT_PARAMS: Params = {
    "C": 1.0,
    "penalty": "l2",
    "max_iter": 500,
}


def suggest_params(trial) -> Params:
    return {
        "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
        "penalty": trial.suggest_categorical("penalty", list(PENALTIES)),
    }


def make_estimator(params: Params) -> LogisticRegression:
    penalty = params["penalty"]
    return LogisticRegression(
        C=params["C"],
        l1_ratio=_L1_RATIO[penalty],
        solver="lbfgs" if penalty == "l2" else "saga",
        class_weight="balanced",
        max_iter=params["max_iter"],
        tol=1e-4 if penalty == "l2" else 1e-3,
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
