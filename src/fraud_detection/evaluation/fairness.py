"""3.4.3 年龄组公平性检查（工单 17）。

把顾客按 customer_age 分成 <50 岁和 ≥50 岁两组，比较两组在同一个阈值下的误报率
（正常客户被判为高风险的比例）及其比值。这个分组只在评估时用，不作为特征放进模型。

比值 = 较低的误报率 ÷ 较高的误报率，越接近 1 越公平（BAF 论文的 predictive equality 写法）。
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
    """返回每组的条数、正常客户数、被误报的正常客户数、误报率，以及两组误报率的比值。"""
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
        "ratio_definition": "较低的误报率 ÷ 较高的误报率，越接近 1 越公平",
    }
