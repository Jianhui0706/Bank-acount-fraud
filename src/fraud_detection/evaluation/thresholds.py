"""Set the thresholds: split the risk score into low / medium / high, one recommendation each.

    High-risk line     threshold where the false positive rate on the validation folds is 5%
    Medium-risk line   threshold where it is MEDIUM_RISK_FPR (10% by default)
    Low risk           below the medium-risk line

Thresholds come from validation predictions on months 0-5 only; months 6-7 just check them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from fraud_detection.config import HIGH_RISK_FPR, MEDIUM_RISK_FPR
from fraud_detection.validation.metrics import rates_at_threshold, threshold_at_fpr

RISK_LEVELS: tuple[str, ...] = ("Low", "Medium", "High")
DECISIONS: dict[str, str] = {
    "Low": "Approve",
    "Medium": "Manual review",
    "High": "Decline for now",  # and send to manual confirmation
}


@dataclass(frozen=True)
class RiskThresholds:
    medium: float  # score >= medium is medium risk
    high: float  # score >= high is high risk
    medium_fpr: float
    high_fpr: float

    def level(self, score: float) -> str:
        if score >= self.high:
            return "High"
        if score >= self.medium:
            return "Medium"
        return "Low"

    def levels(self, scores) -> list[str]:
        return [self.level(float(s)) for s in np.asarray(scores)]

    def to_dict(self) -> dict:
        return asdict(self)


def fit_thresholds(
    y_valid, valid_scores, high_fpr: float = HIGH_RISK_FPR, medium_fpr: float = MEDIUM_RISK_FPR
) -> RiskThresholds:
    """Set the medium and high lines from validation predictions."""
    if medium_fpr <= high_fpr:
        raise ValueError("medium_fpr must be larger than high_fpr (the medium line is lower)")
    return RiskThresholds(
        medium=threshold_at_fpr(y_valid, valid_scores, medium_fpr),
        high=threshold_at_fpr(y_valid, valid_scores, high_fpr),
        medium_fpr=medium_fpr,
        high_fpr=high_fpr,
    )


def threshold_curve(
    y_true, scores, n_points: int = 101, include: tuple[float, ...] = ()
) -> list[dict[str, float]]:
    """Recall, false positive rate, precision and flagged share at n_points thresholds.

    The slider on the model performance page shows the row of the chosen threshold.
    Thresholds are quantiles of the scores, so each slider step moves the flagged share evenly.
    Thresholds in include (the two risk lines) are added so the slider can stop exactly on them.
    """
    scores = np.asarray(scores)
    quantiles = np.linspace(0, 1, n_points)
    thresholds = np.unique(np.concatenate([np.quantile(scores, quantiles), include]))
    curve = []
    for t in thresholds:
        rates = rates_at_threshold(y_true, scores, float(t))
        curve.append(
            {
                "threshold": float(t),
                "recall": rates["recall"],
                "fpr": rates["fpr"],
                "precision": rates["precision"],
                "flagged_share": float((scores >= t).mean()),
            }
        )
    return curve
