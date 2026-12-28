import numpy as np
import pytest

from fraud_detection.model import MODELS, get_model
from fraud_detection.model.xgboost_model import EarlyStoppingXGBClassifier


def test_three_models_from_simple_to_complex():
    assert list(MODELS) == ["logistic_regression", "random_forest", "xgboost"]
    assert get_model("logistic_regression").family == "linear"
    assert get_model("random_forest").family == "tree"
    assert get_model("xgboost").family == "tree"
    with pytest.raises(ValueError):
        get_model("svm")


@pytest.mark.parametrize("name", list(MODELS))
def test_pipeline_fits_and_outputs_probabilities(fake_train_test, name):
    data = fake_train_test
    pipeline = get_model(name).build_pipeline().fit(data.X_train, data.y_train)
    proba = pipeline.predict_proba(data.X_test)[:, 1]
    assert proba.shape == (len(data.X_test),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_class_imbalance_settings():
    # All three models use class weights
    lr = get_model("logistic_regression").make_estimator(
        get_model("logistic_regression").default_params
    )
    rf = get_model("random_forest").make_estimator(get_model("random_forest").default_params)
    assert lr.class_weight == "balanced"
    assert rf.class_weight == "balanced_subsample"
    assert get_model("xgboost").default_params["scale_pos_weight"] == "balanced"


def test_logistic_regression_is_l2_with_lbfgs():
    # Only C is tuned; the penalty is always L2
    spec = get_model("logistic_regression")
    clf = spec.make_estimator(spec.default_params)
    assert (clf.solver, clf.l1_ratio) == ("lbfgs", 0.0)
    assert set(spec.suggest_params(_FakeTrial())) == {"C"}


def test_random_forest_reads_nan_directly(fake_train_test):
    # Random forest gets NaN directly, no median filling (scikit-learn >= 1.4)
    pipeline = get_model("random_forest").build_pipeline({"n_estimators": 20})
    transformed = pipeline.named_steps["preprocess"].fit_transform(fake_train_test.X_train)
    assert transformed.isna().any().any()
    pipeline.fit(fake_train_test.X_train, fake_train_test.y_train)


def test_xgboost_early_stopping_uses_training_data_only(fake_train_test):
    data = fake_train_test
    X = get_model("xgboost").build_pipeline().named_steps["preprocess"].fit_transform(data.X_train)
    clf = EarlyStoppingXGBClassifier(learning_rate=0.3, early_stopping_rounds=5, max_rounds=500)
    clf.fit(X, data.y_train)
    assert 0 <= clf.best_iteration_ < 500
    # Default scale_pos_weight = genuine rows / fraud rows (after the early-stopping hold-out)
    ratio = (data.y_train == 0).sum() / (data.y_train == 1).sum()
    assert clf.scale_pos_weight_ == pytest.approx(ratio, rel=0.05)


class _FakeTrial:
    """Check that the search space builds a model, without running Optuna."""

    def suggest_float(self, name, low, high, log=False):
        return low

    def suggest_int(self, name, low, high, step=1, log=False):
        return low

    def suggest_categorical(self, name, choices):
        return choices[0]


@pytest.mark.parametrize("name", list(MODELS))
def test_search_space_builds_valid_model(name):
    spec = get_model(name)
    params = spec.suggest_params(_FakeTrial())
    spec.build_pipeline(params)
