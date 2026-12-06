"""把 3.2 的每一步串成一个 sklearn Pipeline。

前三步三种模型完全一样：

    1. missing   MissingValueSplitter     6 个特征拆成「数值(NaN)」+「是否缺失」
    2. clean     Cleaner                  velocity_6h 截断到 0，删 device_fraud_count
    3. features  BusinessFeatureBuilder   3.1.3 的新特征

第 4 步按模型不同（3.3.4 的表）：

    模型              是否缺失特征   数值里剩下的 NaN        类别特征编码   标准化
    逻辑回归 linear   保留          训练数据中位数占位       独热编码       需要
    随机森林 tree     保留          直接读                  序号编码       不需要
    XGBoost  tree     保留          直接读                  序号编码       不需要

中位数只是让逻辑回归能算下去的占位，「是否缺失」特征照常保留，缺失的信号由它来表达。

整个 Pipeline 在每一折里只用训练月份 fit，训练和线上预测共用同一个 Pipeline。
month 不在输入里（loader.split_features_target 只取 30 个特征），所以不会被当成特征。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from fraud_detection.config import RANDOM_STATE
from fraud_detection.data.schema import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CATEGORY_VALUES,
    CONSTANT_FEATURES,
    NEGATIVE_AS_MISSING,
    NUMERIC_FEATURES,
    missing_indicator_name,
)
from fraud_detection.preprocessing.cleaning import Cleaner
from fraud_detection.preprocessing.features import NEW_FEATURES, BusinessFeatureBuilder
from fraud_detection.preprocessing.missing import MissingValueSplitter

ModelFamily = Literal["linear", "tree"]

# 新特征里只取 0 / 1 / 2 这种计数的，归到「不用标准化」的一组；其余都是连续数值
_FLAG_LIKE_NEW_FEATURES = ("phone_valid_count",)


def feature_groups(new_features: Sequence[str] = NEW_FEATURES) -> dict[str, list[str]]:
    """第 4 步之前，数据里有哪些列，分成三组。

    numeric      连续数值（拆分后的 6 个缺失特征也在这里，里面有 NaN）
    flags        0 / 1 的「是 / 否」特征和「是否缺失」特征，以及 phone_valid_count
    categorical  5 个类别特征
    """
    numeric = [f for f in NUMERIC_FEATURES if f not in CONSTANT_FEATURES]
    numeric += [f for f in new_features if f not in _FLAG_LIKE_NEW_FEATURES]
    flags = list(BINARY_FEATURES)
    flags += [missing_indicator_name(f) for f in NEGATIVE_AS_MISSING]
    flags += [f for f in new_features if f in _FLAG_LIKE_NEW_FEATURES]
    return {"numeric": numeric, "flags": flags, "categorical": list(CATEGORICAL_FEATURES)}


def _encoder(family: ModelFamily, groups: dict[str, list[str]], pca_components: int | None):
    categories = [CATEGORY_VALUES[c] for c in groups["categorical"]]

    if family == "linear":
        numeric = Pipeline(
            [
                ("impute_median", SimpleImputer(strategy="median")),  # 只给逻辑回归占位
                ("scale", StandardScaler()),
            ]
        )
        transformers = [
            ("numeric", numeric, groups["numeric"]),
            ("flags", "passthrough", groups["flags"]),
            (
                "categorical",
                OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False),
                groups["categorical"],
            ),
        ]
        if pca_components:
            # 3.1.3：主成分只作为逻辑回归的对比实验，加在原有特征后面，不替代业务特征
            pca = Pipeline(
                [
                    ("impute_median", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)),
                ]
            )
            transformers.append(("pca", pca, groups["numeric"]))
        return ColumnTransformer(transformers, verbose_feature_names_out=False)

    if family == "tree":
        if pca_components:
            raise ValueError("PCA 只用在逻辑回归的对比实验里（3.1.3），树模型不加")
        ordinal = OrdinalEncoder(
            categories=categories,
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            encoded_missing_value=np.nan,
        )
        transformers = [
            ("numeric", "passthrough", groups["numeric"]),  # NaN 原样留给模型
            ("flags", "passthrough", groups["flags"]),
            ("categorical", ordinal, groups["categorical"]),
        ]
        return ColumnTransformer(transformers, verbose_feature_names_out=False)

    raise ValueError(f"family 只能是 'linear' 或 'tree'，收到 {family!r}")


def build_preprocessor(
    family: ModelFamily,
    new_features: Sequence[str] = NEW_FEATURES,
    pca_components: int | None = None,
) -> Pipeline:
    """组装预处理 Pipeline。输入是 30 个原始特征的 DataFrame，输出是模型能直接读的 DataFrame。

    family          'linear'（逻辑回归）或 'tree'（随机森林、XGBoost）
    new_features    要加哪些新特征；传空元组就是「不加新特征」，用来做 #09 的对比
    pca_components  只对逻辑回归有效，给数值特征加几个主成分（#11 的对比实验）
    """
    groups = feature_groups(new_features)
    pipeline = Pipeline(
        [
            ("missing", MissingValueSplitter()),
            ("clean", Cleaner()),
            ("features", BusinessFeatureBuilder(features=tuple(new_features))),
            ("encode", _encoder(family, groups, pca_components)),
        ]
    )
    return pipeline.set_output(transform="pandas")
