"""线上预测：加载 models/ 里的模型，一条申请 → 风险概率、风险等级、开卡建议、前 5 个原因。"""

from fraud_detection.inference.predictor import FraudPredictor, RiskResult, to_frame

__all__ = ["FraudPredictor", "RiskResult", "to_frame"]
