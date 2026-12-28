"""训练流程共用的数据准备：从 MySQL 读 Base（报告 2.6），切出 0–5 月（交叉验证用）和 6–7 月（最终测试用）。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fraud_detection import config
from fraud_detection.data.loader import split_features_target
from fraud_detection.database.queries import load_applications
from fraud_detection.validation.splits import split_train_test


@dataclass
class TrainTestData:
    X_train: pd.DataFrame
    y_train: pd.Series
    month_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    month_test: pd.Series


def load_train_test(
    sample_frac: float | None = None, df: pd.DataFrame | None = None
) -> TrainTestData:
    """sample_frac 只用来快速试跑（比如 0.1 = 每个月随机取 10%），正式结果用全部数据。

    df 不传就从数据库读；单元测试传进来假数据，不需要数据库。
    """
    if df is None:
        df = load_applications()
    if sample_frac:
        df = (
            df.groupby("month", group_keys=False)
            .sample(frac=sample_frac, random_state=config.RANDOM_STATE)
            .sort_index()
        )
    train, test = split_train_test(df)
    X_train, y_train, month_train = split_features_target(train)
    X_test, y_test, month_test = split_features_target(test)
    return TrainTestData(X_train, y_train, month_train, X_test, y_test, month_test)
