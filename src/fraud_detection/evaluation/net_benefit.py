"""Net benefit (report section 1.5):

    fraud stopped x loss per fraud case - genuine customers blocked x loss per wrongly blocked customer - manual reviews x cost per review

The model gives the three counts on the test data; the company fills in the three amounts.
    Fraud stopped      fraud marked high risk. Fraud in the medium tier depends on the reviewer: not counted
    Genuine blocked    genuine customers marked high risk
    Manual reviews     medium + high risk (high risk also goes to manual confirmation)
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
