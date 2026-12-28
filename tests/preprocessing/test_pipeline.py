import numpy as np
import pytest

from fraud_detection.data.schema import CONSTANT_FEATURES, MONTH, NEGATIVE_AS_MISSING
from fraud_detection.preprocessing.features import NEW_FEATURES
from fraud_detection.preprocessing.pipeline import build_preprocessor, feature_groups


def test_linear_pipeline_has_no_nan_and_one_hot_categories(fake_xy):
    X, _, _ = fake_xy
    out = build_preprocessor("linear").fit_transform(X)
    assert not out.isna().any().any()  # logistic regression cannot handle NaN
    assert "housing_status_BA" in out.columns  # one-hot encoding
    assert "housing_status" not in out.columns


def test_tree_pipeline_keeps_nan_and_ordinal_encodes(fake_xy):
    X, _, _ = fake_xy
    out = build_preprocessor("tree").fit_transform(X)
    assert out["prev_address_months_count"].isna().any()  # NaN stays for tree models
    assert out["housing_status"].between(0, 6).all()  # ordinal encoding, one column
    assert "housing_status_BA" not in out.columns


@pytest.mark.parametrize("family", ["linear", "tree"])
def test_missing_indicators_kept_for_every_model(fake_xy, family):
    X, _, _ = fake_xy
    out = build_preprocessor(family).fit_transform(X)
    for col in NEGATIVE_AS_MISSING:
        indicator = f"{col}_is_missing"
        assert indicator in out.columns
        # "Is missing" features stay 0 / 1 and match the negatives in the raw data
        assert out[indicator].tolist() == (X[col] < 0).astype(int).tolist()


@pytest.mark.parametrize("family", ["linear", "tree"])
def test_dropped_and_excluded_columns(fake_xy, family):
    X, _, _ = fake_xy
    out = build_preprocessor(family).fit_transform(X)
    for col in CONSTANT_FEATURES:
        assert col not in out.columns
    assert MONTH not in out.columns
    for feature in NEW_FEATURES:
        assert feature in out.columns


def test_velocity_6h_clipped_in_tree_pipeline(fake_xy):
    X, _, _ = fake_xy
    assert (X["velocity_6h"] < 0).any()
    out = build_preprocessor("tree").fit_transform(X)
    assert (out["velocity_6h"] >= 0).all()


def test_median_comes_from_training_data_only(fake_xy):
    # Fitted on training months only: the median ignores the validation part
    X, _, month = fake_xy
    train, valid = X[month <= 1], X[month == 2]
    pipe = build_preprocessor("linear").fit(train)
    imputer = pipe.named_steps["encode"].named_transformers_["numeric"].named_steps["impute_median"]
    numeric_cols = feature_groups()["numeric"]
    col = "prev_address_months_count"
    expected = train[col].where(train[col] >= 0).median()
    assert imputer.statistics_[numeric_cols.index(col)] == pytest.approx(expected)
    pipe.transform(valid)  # validation months are only transformed


def test_unknown_category_does_not_break_prediction(fake_xy):
    X, _, _ = fake_xy
    for family in ("linear", "tree"):
        pipe = build_preprocessor(family).fit(X)
        new = X.head(2).copy()
        new.loc[new.index[0], "device_os"] = "android"
        out = pipe.transform(new)
        assert len(out) == 2


def test_pca_adds_components_only_for_linear(fake_xy):
    X, _, _ = fake_xy
    out = build_preprocessor("linear", pca_components=3).fit_transform(X)
    assert [c for c in out.columns if c.startswith("pca")] == ["pca0", "pca1", "pca2"]
    with pytest.raises(ValueError):
        build_preprocessor("tree", pca_components=3)


def test_without_new_features(fake_xy):
    X, _, _ = fake_xy
    out = build_preprocessor("tree", new_features=()).fit_transform(X)
    assert not set(NEW_FEATURES) & set(out.columns)


def test_output_is_numeric(fake_xy):
    X, _, _ = fake_xy
    for family in ("linear", "tree"):
        out = build_preprocessor(family).fit_transform(X)
        assert all(np.issubdtype(dtype, np.number) for dtype in out.dtypes)
