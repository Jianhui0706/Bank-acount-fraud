"""Small helpers shared by the preprocessing modules."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def require_columns(X: pd.DataFrame, columns: Iterable[str]) -> None:
    """Check that the input is a DataFrame with the needed columns, or raise a clear error."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            f"Preprocessing needs a pandas DataFrame (features are found by name), got {type(X).__name__}"
        )
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise KeyError(f"The input is missing these columns: {missing}")
