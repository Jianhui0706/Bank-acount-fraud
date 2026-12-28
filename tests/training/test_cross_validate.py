import pytest

from fraud_detection.model import get_model
from fraud_detection.training.cross_validate import cross_validate_model


def test_four_folds_and_out_of_fold_scores(fake_train_test):
    data = fake_train_test
    result = cross_validate_model(
        get_model("logistic_regression"), data.X_train, data.y_train, data.month_train
    )
    assert [f["valid_month"] for f in result.folds] == [2, 3, 4, 5]
    assert [f["train_months"] for f in result.folds] == ["0-1", "0-2", "0-3", "0-4"]
    # Validation predictions only cover months 2-5
    assert set(data.month_train.loc[result.oof_scores.index]) == {2, 3, 4, 5}
    assert 0 <= result.mean_recall <= 1
    assert len(result.fold_table()) == 5  # 4 folds + mean


def test_refuses_test_months(fake_train_test):
    data = fake_train_test
    with pytest.raises(ValueError, match="6-7"):
        cross_validate_model(get_model("xgboost"), data.X_test, data.y_test, data.month_test)


def test_pca_and_feature_ablation_options(fake_train_test):
    data = fake_train_test
    spec = get_model("logistic_regression")
    with_pca = cross_validate_model(
        spec, data.X_train, data.y_train, data.month_train, pca_components=3
    )
    no_new = cross_validate_model(
        spec, data.X_train, data.y_train, data.month_train, new_features=()
    )
    assert len(with_pca.folds) == len(no_new.folds) == 4
