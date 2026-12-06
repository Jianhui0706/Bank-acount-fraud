"""线上预测：后端启动时加载一次，之后每来一条申请只做预测（2.1 第 2 步、3.5）。

    一条申请（30 个特征）→ 风险概率 → 风险等级（低 / 中 / 高）→ 开卡建议 → 前 5 个原因

预处理就是训练时保存在 model.joblib 里的那个 Pipeline，所以和训练时的处理完全一致。
柜员留空的选填项传 None 即可，会按缺失处理。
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
    risk_level: str  # 低 / 中 / 高
    decision: str  # 通过 / 转人工复核 / 暂不通过
    top_reasons: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def to_frame(applications: Mapping | Sequence[Mapping] | pd.DataFrame) -> pd.DataFrame:
    """把一条或多条申请整理成 30 列、顺序固定的 DataFrame；None 变成 NaN。"""
    if isinstance(applications, pd.DataFrame):
        frame = applications
    elif isinstance(applications, Mapping):
        frame = pd.DataFrame([dict(applications)])
    else:
        frame = pd.DataFrame([dict(a) for a in applications])
    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    if missing:
        raise KeyError(f"申请里缺少这些特征：{missing}")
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
                f"没找到 {model_path}，请先运行 python -m fraud_detection.training.train_final"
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
        """从 6–7 月测试数据里随机取一条申请（「载入示例顾客」按钮用）。"""
        if self.samples is None or self.samples.empty:
            raise FileNotFoundError(f"没有 {config.SAMPLE_FILE}，请重新运行 train_final")
        row = self.samples.sample(1, random_state=seed).iloc[0]
        return {k: _python_value(v) for k, v in row.items()}


def _python_value(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    return value
