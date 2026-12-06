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
