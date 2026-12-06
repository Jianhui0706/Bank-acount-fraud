"""测试共用的数据：按真实结构造的假数据（见 fraud_detection.data.synthetic）。"""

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
    """1.2 万条假申请切成 0–5 月和 6–7 月，模型相关的测试共用。"""
    from fraud_detection.training.data import load_train_test

    return load_train_test(df=make_fake_applications(n_rows=12_000, seed=2))


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory, fake_train_test):
    """用默认超参数在假数据上跑一遍 train_final，得到一个完整的 models/ 目录。"""
    from fraud_detection.training.train_final import _defaults_as_best_params, train_and_evaluate

    model_dir = tmp_path_factory.mktemp("models")
    train_and_evaluate(fake_train_test, _defaults_as_best_params(), model_dir, verbose=False)
    return model_dir
