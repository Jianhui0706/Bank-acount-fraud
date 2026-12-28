"""Time series cross-validation: walk-forward with an expanding window.

Months 6-7 are set aside as the final test and never used to choose anything. 4 folds on 0-5:

                 m0     m1     m2     m3     m4     m5     m6     m7
    Fold 1       train  train  valid
    Fold 2       train  train  train  valid
    Fold 3       train  train  train  train  valid
    Fold 4       train  train  train  train  train  valid
    Final test   train  train  train  train  train  train  test   test
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd

from fraud_detection.config import TEST_MONTHS, TRAIN_MONTHS, VALID_MONTHS
from fraud_detection.data.schema import MONTH


class WalkForwardSplit:
    """sklearn-style splitter by month. Usage:

        cv = WalkForwardSplit()
        for train_idx, valid_idx in cv.split(X, y, groups=month):
            ...

    Each fold trains on all months before the validation month and validates on that month only.
    """

    def __init__(self, valid_months: Sequence[int] = VALID_MONTHS):
        self.valid_months = tuple(valid_months)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self.valid_months)

    def split(self, X=None, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if groups is None:
            raise ValueError("WalkForwardSplit needs groups=month (the month of every application)")
        months = np.asarray(groups)
        for valid_month in self.valid_months:
            train_idx = np.flatnonzero(months < valid_month)
            valid_idx = np.flatnonzero(months == valid_month)
            if len(train_idx) == 0 or len(valid_idx) == 0:
                raise ValueError(
                    f"No training or validation data for validation month {valid_month}"
                )
            yield train_idx, valid_idx

    def describe(self) -> list[dict[str, object]]:
        """Training months and validation month of each fold, for printing and documentation."""
        return [
            {"fold": i + 1, "train_months": list(range(m)), "valid_month": m}
            for i, m in enumerate(self.valid_months)
        ]


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by month into training (0-5) and final test (6-7)."""
    train = df[df[MONTH].isin(TRAIN_MONTHS)].reset_index(drop=True)
    test = df[df[MONTH].isin(TEST_MONTHS)].reset_index(drop=True)
    return train, test
