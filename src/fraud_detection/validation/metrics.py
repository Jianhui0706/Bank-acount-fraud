"""Scoring functions.

Fraud is only 1.10% of the data: predicting "genuine" for everyone is 98.9% accurate, so accuracy is useless.

    Recall@5%FPR   fraud caught while wrongly blocking at most 5% of genuine customers (main metric)
    PR-AUC         area under the precision-recall curve, as average precision (second metric)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

from fraud_detection.config import TARGET_FPR


def _operating_point(y_true, y_score, max_fpr: float) -> tuple[float, float, float]:
    """Best recall among thresholds with FPR <= max_fpr. Returns (recall, fpr, threshold).

    Rule: score >= threshold means fraud.
    """
    y_true = np.asarray(y_true)
    if y_true.min() == y_true.max():
        raise ValueError("y_true has only one class, recall and FPR cannot be computed")
    fpr, tpr, thresholds = roc_curve(y_true, y_score, drop_intermediate=False)
    idx = np.flatnonzero(fpr <= max_fpr)[-1]  # fpr increases, so the last point has the best recall
    return float(tpr[idx]), float(fpr[idx]), float(thresholds[idx])


def recall_at_fpr(y_true, y_score, max_fpr: float = TARGET_FPR) -> float:
    """Best recall with a false positive rate of at most max_fpr (default 5%)."""
    return _operating_point(y_true, y_score, max_fpr)[0]


def threshold_at_fpr(y_true, y_score, max_fpr: float = TARGET_FPR) -> float:
    """Threshold where the false positive rate is at most max_fpr (score >= threshold is fraud)."""
    return _operating_point(y_true, y_score, max_fpr)[2]


def pr_auc(y_true, y_score) -> float:
    """PR-AUC as average precision. Random guessing gives the fraud share (about 0.011)."""
    return float(average_precision_score(y_true, y_score))


def rates_at_threshold(y_true, y_score, threshold: float) -> dict[str, float]:
    """Recall, false positive rate and precision at a given threshold."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(y_score) >= threshold
    n_pos, n_neg = y_true.sum(), (~y_true).sum()
    tp = (flagged & y_true).sum()
    fp = (flagged & ~y_true).sum()
    return {
        "recall": float(tp / n_pos) if n_pos else float("nan"),
        "fpr": float(fp / n_neg) if n_neg else float("nan"),
        "precision": float(tp / flagged.sum()) if flagged.sum() else float("nan"),
    }


def score_report(y_true, y_score, max_fpr: float = TARGET_FPR) -> dict[str, float]:
    """Main metric, second metric and threshold in one go, for cross-validation and the final test."""
    recall, fpr, threshold = _operating_point(y_true, y_score, max_fpr)
    return {
        "recall_at_5fpr": recall,
        "pr_auc": pr_auc(y_true, y_score),
        "threshold_at_5fpr": threshold,
        "fpr_at_threshold": fpr,
    }
