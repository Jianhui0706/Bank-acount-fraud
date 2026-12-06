"""3.3.2 随机森林。

原理：很多棵比较深的决策树（bias 低、variance 高），每棵树只看随机抽出来的一部分数据和一部分特征，
最后取平均，把 variance 降下来。
为什么选它：能学到「几个条件同时出现才可疑」这种组合关系；不需要标准化，能直接读 NaN
（scikit-learn 1.4 起），对异常值不敏感，对超参数不太挑。

    不平衡处理   class_weight="balanced_subsample"
    控制时间     每棵树只用 max_samples 比例的数据（下采样），见 TRAIN_SAMPLE_FRACTION
    要调的超参数  树的数量、最大深度、最小叶子样本数、每次分裂的特征比例
    预处理       直接读 NaN + 序号编码（family="tree"）
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from fraud_detection.config import RANDOM_STATE
from fraud_detection.model.base import ModelSpec, Params

# 每棵树随机抽多少比例的训练数据。80 万条训练数据时约 16 万条一棵树，主要是为了控制时间。
TRAIN_SAMPLE_FRACTION = 0.2

DEFAULT_PARAMS: Params = {
    "n_estimators": 300,
    "max_depth": 16,
    "min_samples_leaf": 20,
    "max_features": "sqrt",
}


def suggest_params(trial) -> Params:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 6, 24),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 200, log=True),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
    }


def make_estimator(params: Params) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        max_samples=TRAIN_SAMPLE_FRACTION,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


SPEC = ModelSpec(
    name="random_forest",
    display_name="随机森林",
    family="tree",
    default_params=DEFAULT_PARAMS,
    suggest_params=suggest_params,
    make_estimator=make_estimator,
)
