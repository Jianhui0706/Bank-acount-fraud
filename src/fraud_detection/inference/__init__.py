"""Online prediction: load the model from models/ and turn an application into a risk result."""

from fraud_detection.inference.predictor import FraudPredictor, RiskResult, to_frame

__all__ = ["FraudPredictor", "RiskResult", "to_frame"]
