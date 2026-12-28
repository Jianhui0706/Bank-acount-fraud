"""Online prediction: the backend loads the model once, then only predicts.

    One application (30 features) -> risk score -> risk level -> recommendation -> top 5 reasons

Preprocessing is the pipeline saved in model.joblib, so it is identical to training.
Optional items the teller leaves blank are passed as None and treated as missing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.data.schema import CATEGORICAL_FEATURES, RAW_FEATURES
from fraud_detection.evaluation.explain import ShapExplainer
from fraud_detection.evaluation.thresholds import DECISIONS, RiskThresholds


@dataclass
class RiskResult:
    fraud_probability: float
    risk_level: str  # Low / Medium / High
    decision: str  # Approve / Manual review / Decline for now
    top_reasons: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def to_frame(applications: Mapping | Sequence[Mapping] | pd.DataFrame) -> pd.DataFrame:
    """Turn one or more applications into a DataFrame with 30 ordered columns; None becomes NaN."""
    if isinstance(applications, pd.DataFrame):
        frame = applications
    elif isinstance(applications, Mapping):
        frame = pd.DataFrame([dict(applications)])
    else:
        frame = pd.DataFrame([dict(a) for a in applications])
    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    if missing:
        raise KeyError(f"The application is missing these features: {missing}")
    frame = frame[RAW_FEATURES].copy()
    for col in RAW_FEATURES:
        if col not in CATEGORICAL_FEATURES:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


class FraudPredictor:
    def __init__(
        self,
        pipeline,
        info: dict,
        background: pd.DataFrame,
        samples: pd.DataFrame | None = None,
    ):
        self.pipeline = pipeline
        self.info = info
        self.thresholds = RiskThresholds(**info["thresholds"])
        self.explainer = ShapExplainer(pipeline, background)
        self.samples = samples

    @classmethod
    def load(cls, model_dir: Path | str | None = None) -> FraudPredictor:
        model_dir = Path(model_dir or config.MODEL_DIR)
        model_path = model_dir / config.MODEL_FILE
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found, run python -m fraud_detection.training.train_final first"
            )
        samples_path = model_dir / config.SAMPLE_FILE
        return cls(
            pipeline=joblib.load(model_path),
            info=json.loads((model_dir / config.INFO_FILE).read_text()),
            background=pd.read_parquet(model_dir / config.BACKGROUND_FILE),
            samples=pd.read_parquet(samples_path) if samples_path.exists() else None,
        )

    @property
    def model_version(self) -> str:
        return self.info["model_version"]

    def predict(self, applications) -> list[RiskResult]:
        X = to_frame(applications)
        probabilities = self.pipeline.predict_proba(X)[:, 1]
        reasons = self.explainer.top_reasons(X, k=5)
        results = []
        for p, r in zip(probabilities, reasons, strict=True):
            level = self.thresholds.level(float(p))
            results.append(
                RiskResult(
                    fraud_probability=round(float(p), 5),
                    risk_level=level,
                    decision=DECISIONS[level],
                    top_reasons=r,
                )
            )
        return results

    def predict_one(self, application: Mapping) -> RiskResult:
        return self.predict(application)[0]

    def sample_application(self, seed: int | None = None) -> dict[str, Any]:
        """Pick a random application from the test months 6-7 (for the "Load sample" button)."""
        if self.samples is None or self.samples.empty:
            raise FileNotFoundError(f"{config.SAMPLE_FILE} not found, run train_final again")
        row = self.samples.sample(1, random_state=seed).iloc[0]
        return {k: _python_value(v) for k, v in row.items()}


def _python_value(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    return value
