"""3.4.2 定阈值：把风险概率分成低 / 中 / 高三档，对应三种开卡建议（1.3）。

    高风险线   各折验证预测（2–5 月）上误报率 5% 对应的阈值
    中风险线   各折验证预测上误报率 MEDIUM_RISK_FPR（默认 10%）对应的阈值
    低风险     低于中风险线

阈值只用 0–5 月的验证预测来定，6–7 月测试集只用来检查这个阈值的实际表现。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from fraud_detection.config import HIGH_RISK_FPR, MEDIUM_RISK_FPR
from fraud_detection.validation.metrics import rates_at_threshold, threshold_at_fpr

RISK_LEVELS: tuple[str, ...] = ("低", "中", "高")
DECISIONS: dict[str, str] = {
    "低": "通过",
    "中": "转人工复核",
    "高": "暂不通过",  # 暂不通过并转人工确认
}


@dataclass(frozen=True)
class RiskThresholds:
    medium: float  # 分数 >= medium 为中风险
    high: float  # 分数 >= high 为高风险
    medium_fpr: float
    high_fpr: float

    def level(self, score: float) -> str:
        if score >= self.high:
            return "高"
        if score >= self.medium:
            return "中"
        return "低"

    def levels(self, scores) -> list[str]:
        return [self.level(float(s)) for s in np.asarray(scores)]

    def to_dict(self) -> dict:
        return asdict(self)


def fit_thresholds(
    y_valid, valid_scores, high_fpr: float = HIGH_RISK_FPR, medium_fpr: float = MEDIUM_RISK_FPR
) -> RiskThresholds:
    """用验证预测定出中、高两条线。"""
    if medium_fpr <= high_fpr:
        raise ValueError("中风险线的误报率要比高风险线大（中风险线更低、更宽松）")
    return RiskThresholds(
        medium=threshold_at_fpr(y_valid, valid_scores, medium_fpr),
        high=threshold_at_fpr(y_valid, valid_scores, high_fpr),
        medium_fpr=medium_fpr,
        high_fpr=high_fpr,
    )


def threshold_curve(
    y_true, scores, n_points: int = 101, include: tuple[float, ...] = ()
) -> list[dict[str, float]]:
    """阈值从低到高取 n_points 个点，每个点算召回率、误报率、精确率和被拦下的比例。

    模型效果展示页的阈值滑块用它：拖到哪个阈值，就显示那一行（用户故事 5）。
    阈值取在分数的分位数上，这样滑块每一格移动的「被拦下比例」差不多；
    include 里的阈值（中、高风险线）也加进去，滑块能正好停在这两条线上。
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
