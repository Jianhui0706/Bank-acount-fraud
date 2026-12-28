"""3.4.1 打分函数。

欺诈只占 1.10%，全判成「正常」准确率也有 98.9%，所以不看准确率。

    Recall@5%FPR   先规定「最多只能冤枉 5% 的正常客户」，在这个前提下能抓到多少骗子（主指标）
    PR-AUC         精确率-召回率曲线下的面积，用 average precision 计算（参考指标）
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

from fraud_detection.config import TARGET_FPR


def _operating_point(y_true, y_score, max_fpr: float) -> tuple[float, float, float]:
    """在误报率不超过 max_fpr 的阈值里，找召回率最高的那个。返回 (召回率, 误报率, 阈值)。

    判定规则：分数 >= 阈值 判为欺诈。
    """
    y_true = np.asarray(y_true)
    if y_true.min() == y_true.max():
        raise ValueError("y_true 里只有一个类别，算不了召回率和误报率")
    fpr, tpr, thresholds = roc_curve(y_true, y_score, drop_intermediate=False)
    idx = np.flatnonzero(fpr <= max_fpr)[-1]  # fpr 递增，最后一个满足条件的点召回率最高
    return float(tpr[idx]), float(fpr[idx]), float(thresholds[idx])


def recall_at_fpr(y_true, y_score, max_fpr: float = TARGET_FPR) -> float:
    """误报率不超过 max_fpr（默认 5%）时的最高召回率。"""
    return _operating_point(y_true, y_score, max_fpr)[0]


def threshold_at_fpr(y_true, y_score, max_fpr: float = TARGET_FPR) -> float:
    """误报率不超过 max_fpr 时对应的阈值（分数 >= 阈值 判为欺诈）。"""
    return _operating_point(y_true, y_score, max_fpr)[2]


def pr_auc(y_true, y_score) -> float:
    """PR-AUC，用 average precision 计算。随机猜的基准就是欺诈占比（约 0.011）。"""
    return float(average_precision_score(y_true, y_score))


def rates_at_threshold(y_true, y_score, threshold: float) -> dict[str, float]:
    """给定阈值时的召回率、误报率和精确率。阈值滑块、公平性检查都用它。"""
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
    """一次算齐主指标、参考指标和对应的阈值，交叉验证和最终测试都用它。"""
    recall, fpr, threshold = _operating_point(y_true, y_score, max_fpr)
    return {
        "recall_at_5fpr": recall,
        "pr_auc": pr_auc(y_true, y_score),
        "threshold_at_5fpr": threshold,
        "fpr_at_threshold": fpr,
    }
