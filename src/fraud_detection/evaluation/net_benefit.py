"""净收益（报告 1.5）：

    净收益 = 拦住的欺诈数 × 单笔欺诈损失 − 误拦的好客户数 × 单个误拦损失 − 转人工的申请数 × 单笔审核成本

三个数量由模型在测试数据上给出，三个金额由公司自己填。数量按三档建议来数：
    拦住的欺诈      判为高风险（暂不通过）的欺诈。中风险里的欺诈要靠审核员发现，保守起见不算
    误拦的好客户    判为高风险的正常客户
    转人工的申请    中风险 + 高风险（高风险也要转人工确认，见报告 1.3）
"""

from __future__ import annotations

import numpy as np

from fraud_detection.evaluation.thresholds import RiskThresholds


def benefit_counts(y_true, scores, thresholds: RiskThresholds) -> dict[str, int]:
    fraud = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores)
    high = scores >= thresholds.high
    return {
        "blocked_fraud": int((high & fraud).sum()),
        "blocked_good": int((high & ~fraud).sum()),
        "manual_review": int((scores >= thresholds.medium).sum()),
    }


def net_benefit(
    counts: dict[str, int], fraud_loss: float, false_block_loss: float, review_cost: float
) -> float:
    return (
        counts["blocked_fraud"] * fraud_loss
        - counts["blocked_good"] * false_block_loss
        - counts["manual_review"] * review_cost
    )
