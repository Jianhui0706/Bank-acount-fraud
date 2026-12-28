"""Training data: read Base from MySQL, split into months 0-5 (cross-validation) and 6-7 (test)."""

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
    """sample_frac is for quick trials only (0.1 = a random 10% of each month).

    Without df the data comes from the database; unit tests pass fake data and need no database.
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
