"""Shared test data: fake data with the real structure (see fraud_detection.data.synthetic)."""

import pandas as pd
import pytest

from fraud_detection.data.loader import split_features_target
from fraud_detection.data.synthetic import make_fake_applications


@pytest.fixture(scope="session")
def fake_df() -> pd.DataFrame:
    return make_fake_applications(n_rows=3_000, seed=0)


@pytest.fixture()
def fake_xy(fake_df):
    return split_features_target(fake_df)


@pytest.fixture(scope="session")
def fake_train_test():
    """12,000 fake applications split into months 0-5 and 6-7, shared by the model tests."""
    from fraud_detection.training.data import load_train_test

    return load_train_test(df=make_fake_applications(n_rows=12_000, seed=2))


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory, fake_train_test):
    """Run train_final with default hyperparameters on fake data to get a full models/ folder."""
    from fraud_detection.training.train_final import _defaults_as_best_params, train_and_evaluate

    model_dir = tmp_path_factory.mktemp("models")
    train_and_evaluate(fake_train_test, _defaults_as_best_params(), model_dir, verbose=False)
    return model_dir
