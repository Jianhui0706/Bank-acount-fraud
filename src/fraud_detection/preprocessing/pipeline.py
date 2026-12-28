"""Join the preprocessing steps into one sklearn pipeline.

The first three steps are the same for all models:

    1. missing   MissingValueSplitter     6 features become value (NaN) + "is missing"
    2. clean     Cleaner                  cap velocity_6h at 0, drop device_fraud_count
    3. features  BusinessFeatureBuilder   add the new features

Step 4 depends on the model:

    Model                        "Is missing"   Remaining NaN                 Categories   Standardised
    Logistic regression linear   kept           training median placeholder   one-hot      yes
    Random forest       tree     kept           read directly                 ordinal      no
    XGBoost             tree     kept           read directly                 ordinal      no

The median only lets logistic regression compute; the "is missing" feature carries the signal.

Each fold fits the pipeline on its training months only. Prediction uses the same pipeline.
month is not part of the input (split_features_target keeps the 30 features), so it is no feature.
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

# New features that are small counts (0 / 1 / 2) need no standardisation; the rest are continuous
_FLAG_LIKE_NEW_FEATURES = ("phone_valid_count",)


def feature_groups(new_features: Sequence[str] = NEW_FEATURES) -> dict[str, list[str]]:
    """Columns that exist before step 4, in three groups.

    numeric      continuous values (including the 6 split features, which contain NaN)
    flags        yes / no features, "is missing" features and phone_valid_count
    categorical  the 5 categorical features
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
                ("impute_median", SimpleImputer(strategy="median")),  # logistic regression only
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
            # PCA is only an experiment for logistic regression; components are added, nothing replaced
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
            raise ValueError("PCA is only tested with logistic regression, not with tree models")
        ordinal = OrdinalEncoder(
            categories=categories,
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            encoded_missing_value=np.nan,
        )
        transformers = [
            ("numeric", "passthrough", groups["numeric"]),  # NaN goes to the model as it is
            ("flags", "passthrough", groups["flags"]),
            ("categorical", ordinal, groups["categorical"]),
        ]
        return ColumnTransformer(transformers, verbose_feature_names_out=False)

    raise ValueError(f"family must be 'linear' or 'tree', got {family!r}")


def build_preprocessor(
    family: ModelFamily,
    new_features: Sequence[str] = NEW_FEATURES,
    pca_components: int | None = None,
) -> Pipeline:
    """Build the preprocessing pipeline: 30 raw features in, a model-ready DataFrame out.

    family          'linear' (logistic regression) or 'tree' (random forest, XGBoost)
    new_features    which new features to add; an empty tuple means none
    pca_components  logistic regression only: how many components to add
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
