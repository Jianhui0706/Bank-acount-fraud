"""Fairness check by age group.

Splits customers into <50 and >=50 by customer_age and compares their false positive rates
(share of genuine customers marked high risk) at the same threshold. Never used as a feature.

Ratio = lower rate / higher rate; closer to 1 is fairer ("predictive equality" in the BAF paper).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.config import AGE_GROUP_CUTOFF

AGE_GROUPS: tuple[str, str] = (f"<{AGE_GROUP_CUTOFF}", f"≥{AGE_GROUP_CUTOFF}")


def age_group(customer_age, cutoff: int = AGE_GROUP_CUTOFF) -> pd.Series:
    age = pd.Series(customer_age)
    return pd.Series(
        np.where(age < cutoff, f"<{cutoff}", f"≥{cutoff}"), index=age.index, name="age_group"
    )


def fpr_by_age_group(y_true, scores, customer_age, threshold: float) -> dict:
    """Rows, genuine customers, false positives and false positive rate per group, plus the ratio."""
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(scores) >= threshold
    groups = age_group(np.asarray(customer_age)).to_numpy()

    rows = []
    for g in AGE_GROUPS:
        in_group = groups == g
        negatives = in_group & ~y
        false_positives = negatives & flagged
        n_neg = int(negatives.sum())
        rows.append(
            {
                "group": g,
                "n": int(in_group.sum()),
                "n_negative": n_neg,
                "false_positives": int(false_positives.sum()),
                "fpr": float(false_positives.sum() / n_neg) if n_neg else float("nan"),
            }
        )
    fprs = [r["fpr"] for r in rows]
    ratio = float(min(fprs) / max(fprs)) if max(fprs) > 0 else float("nan")
    return {
        "threshold": float(threshold),
        "groups": rows,
        "fpr_ratio": ratio,
        "ratio_definition": "lower false positive rate / higher false positive rate, closer to 1 is fairer",
    }
