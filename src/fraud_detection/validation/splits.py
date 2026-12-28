"""3.1.5 交叉验证：Time Series Cross-Validation 中的 walk-forward（扩展窗口）。

8 个月里，6–7 月先拿出来留作最终测试，调参和选模型时始终不碰。0–5 月做 4 折：

             0月   1月   2月   3月   4月   5月   6月   7月
    第1折    训练  训练  验证
    第2折    训练  训练  训练  验证
    第3折    训练  训练  训练  训练  验证
    第4折    训练  训练  训练  训练  训练  验证
    最终测试  训练  训练  训练  训练  训练  训练  测试  测试
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd

from fraud_detection.config import TEST_MONTHS, TRAIN_MONTHS, VALID_MONTHS
from fraud_detection.data.schema import MONTH


class WalkForwardSplit:
    """sklearn 风格的划分器，按月份切分。用法：

        cv = WalkForwardSplit()
        for train_idx, valid_idx in cv.split(X, y, groups=month):
            ...

    每一折的训练集是验证月份之前的所有月份（扩展窗口），验证集只有那一个月。
    """

    def __init__(self, valid_months: Sequence[int] = VALID_MONTHS):
        self.valid_months = tuple(valid_months)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self.valid_months)

    def split(self, X=None, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if groups is None:
            raise ValueError("WalkForwardSplit 需要 groups=month（每条申请所在的月份）")
        months = np.asarray(groups)
        for valid_month in self.valid_months:
            train_idx = np.flatnonzero(months < valid_month)
            valid_idx = np.flatnonzero(months == valid_month)
            if len(train_idx) == 0 or len(valid_idx) == 0:
                raise ValueError(f"验证月份 {valid_month} 没有训练数据或验证数据")
            yield train_idx, valid_idx

    def describe(self) -> list[dict[str, object]]:
        """每一折用哪些月份训练、哪个月验证，方便打印和写文档。"""
        return [
            {"fold": i + 1, "train_months": list(range(m)), "valid_month": m}
            for i, m in enumerate(self.valid_months)
        ]


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按月份切出训练部分（0–5 月）和最终测试部分（6–7 月）。"""
    train = df[df[MONTH].isin(TRAIN_MONTHS)].reset_index(drop=True)
    test = df[df[MONTH].isin(TEST_MONTHS)].reset_index(drop=True)
    return train, test
