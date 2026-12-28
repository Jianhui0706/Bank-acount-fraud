"""预处理模块共用的小工具。"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def require_columns(X: pd.DataFrame, columns: Iterable[str]) -> None:
    """确认输入是 DataFrame 且包含需要的列，否则给出清楚的报错。"""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            f"预处理需要 pandas DataFrame（要靠列名找特征），收到的是 {type(X).__name__}"
        )
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise KeyError(f"输入数据里缺少这些列：{missing}")
