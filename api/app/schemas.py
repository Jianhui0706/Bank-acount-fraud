"""接口的输入输出格式，用 Pydantic 校验（计划书 2.3、工单 19）。

一条申请 = 30 个特征。柜员填 10 项（其中 4 项可以留空），系统带入 20 项（2.2）。
6 个会缺失的特征可以传 null，也可以照原始数据的写法传负数。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.data.schema import CATEGORY_VALUES

Channel = Literal["柜台", "线上"]
RiskLevel = Literal["低", "中", "高"]
Decision = Literal["通过", "转人工复核", "暂不通过"]
ZeroOne = Literal[0, 1]

PaymentType = Literal[tuple(CATEGORY_VALUES["payment_type"])]
EmploymentStatus = Literal[tuple(CATEGORY_VALUES["employment_status"])]
HousingStatus = Literal[tuple(CATEGORY_VALUES["housing_status"])]
Source = Literal[tuple(CATEGORY_VALUES["source"])]
DeviceOs = Literal[tuple(CATEGORY_VALUES["device_os"])]


class ApplicationFeatures(BaseModel):
    """一条开户申请的 30 个特征。"""

    model_config = ConfigDict(extra="forbid")

    # ---------- 柜员填写的 10 项 ----------
    income: float = Field(gt=0, le=1, description="收入（分位数，0.1–0.9）")
    customer_age: int = Field(ge=10, le=90, description="年龄（按 10 岁分组）")
    employment_status: EmploymentStatus
    housing_status: HousingStatus
    proposed_credit_limit: float = Field(ge=0, description="申请的信用额度")
    payment_type: PaymentType
    # 下面四项顾客答不上来可以留空（null），系统按缺失处理
    intended_balcon_amount: float | None = Field(
        default=None, description="计划存入金额（负数或 null = 缺失）"
    )
    current_address_months_count: float | None = Field(default=None, ge=-1)
    prev_address_months_count: float | None = Field(default=None, ge=-1)
    bank_months_count: float | None = Field(default=None, ge=-1)

    # ---------- 系统带入的 20 项 ----------
    credit_risk_score: float = Field(description="内部信用分，可以为负")
    has_other_cards: ZeroOne
    bank_branch_count_8w: float = Field(ge=0)
    zip_count_4w: float = Field(ge=0)
    phone_home_valid: ZeroOne
    phone_mobile_valid: ZeroOne
    name_email_similarity: float = Field(ge=0, le=1)
    email_is_free: ZeroOne
    date_of_birth_distinct_emails_4w: float = Field(ge=0)
    velocity_6h: float = Field(description="负数会被截断到 0")
    velocity_24h: float = Field(ge=0)
    velocity_4w: float = Field(ge=0)
    days_since_request: float = Field(ge=0)
    device_os: DeviceOs
    session_length_in_minutes: float | None = Field(ge=-1, description="-1 或 null = 缺失")
    keep_alive_session: ZeroOne
    device_distinct_emails_8w: float | None = Field(ge=-1, description="-1 或 null = 缺失")
    device_fraud_count: float = Field(default=0, ge=0)
    source: Source
    foreign_request: ZeroOne


class PredictRequest(BaseModel):
    """POST /predict 的输入。柜台页面和线上开卡系统共用（用户故事 1、4）。"""

    model_config = ConfigDict(extra="forbid")

    channel: Channel
    features: ApplicationFeatures


class Reason(BaseModel):
    feature: str
    label: str
    value: Any = None
    shap: float
    direction: Literal["升高风险", "降低风险"]


class PredictResponse(BaseModel):
    id: int
    created_at: datetime
    channel: Channel
    model_version: str
    fraud_probability: float
    risk_level: RiskLevel
    decision: Decision
    top_reasons: list[Reason]


class PredictionRecord(BaseModel):
    """GET /predictions 返回的一条评估记录。"""

    id: int
    created_at: datetime
    channel: str
    model_version: str
    fraud_probability: float
    risk_level: str
    decision: str


class SampleResponse(BaseModel):
    """GET /sample：6–7 月测试数据里的一条申请。"""

    features: ApplicationFeatures


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    database: bool
