"""Input and output formats of the API, validated with Pydantic.

One application = 30 features: 10 from the teller (4 may be blank), 20 from the bank's systems.
The 6 features that can be missing accept null, or a negative number as in the raw data.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.data.schema import CATEGORY_VALUES

Channel = Literal["Branch", "Online"]
RiskLevel = Literal["Low", "Medium", "High"]
Decision = Literal["Approve", "Manual review", "Decline for now"]
ZeroOne = Literal[0, 1]

PaymentType = Literal[tuple(CATEGORY_VALUES["payment_type"])]
EmploymentStatus = Literal[tuple(CATEGORY_VALUES["employment_status"])]
HousingStatus = Literal[tuple(CATEGORY_VALUES["housing_status"])]
Source = Literal[tuple(CATEGORY_VALUES["source"])]
DeviceOs = Literal[tuple(CATEGORY_VALUES["device_os"])]


class ApplicationFeatures(BaseModel):
    """The 30 features of one account opening application."""

    model_config = ConfigDict(extra="forbid")

    # ---------- 10 items filled in by the teller ----------
    income: float = Field(gt=0, le=1, description="Income (quantile, 0.1-0.9)")
    customer_age: int = Field(ge=10, le=90, description="Age (10-year groups)")
    employment_status: EmploymentStatus
    housing_status: HousingStatus
    proposed_credit_limit: float = Field(ge=0, description="Proposed credit limit")
    payment_type: PaymentType
    # These four may be left blank (null) and are then treated as missing
    intended_balcon_amount: float | None = Field(
        default=None, description="Intended transfer amount (negative or null = missing)"
    )
    current_address_months_count: float | None = Field(default=None, ge=-1)
    prev_address_months_count: float | None = Field(default=None, ge=-1)
    bank_months_count: float | None = Field(default=None, ge=-1)

    # ---------- 20 items filled in by the bank's systems ----------
    credit_risk_score: float = Field(description="Internal credit risk score, may be negative")
    has_other_cards: ZeroOne
    bank_branch_count_8w: float = Field(ge=0)
    zip_count_4w: float = Field(ge=0)
    phone_home_valid: ZeroOne
    phone_mobile_valid: ZeroOne
    name_email_similarity: float = Field(ge=0, le=1)
    email_is_free: ZeroOne
    date_of_birth_distinct_emails_4w: float = Field(ge=0)
    velocity_6h: float = Field(description="Negative values are capped at 0")
    velocity_24h: float = Field(ge=0)
    velocity_4w: float = Field(ge=0)
    days_since_request: float = Field(ge=0)
    device_os: DeviceOs
    session_length_in_minutes: float | None = Field(ge=-1, description="-1 or null = missing")
    keep_alive_session: ZeroOne
    device_distinct_emails_8w: float | None = Field(ge=-1, description="-1 or null = missing")
    device_fraud_count: float = Field(default=0, ge=0)
    source: Source
    foreign_request: ZeroOne


class PredictRequest(BaseModel):
    """Input of POST /predict, shared by the branch page and the online account-opening system."""

    model_config = ConfigDict(extra="forbid")

    channel: Channel
    features: ApplicationFeatures


class Reason(BaseModel):
    feature: str
    label: str
    value: Any = None
    shap: float
    direction: Literal["Raises risk", "Lowers risk"]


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
    """One assessment record returned by GET /predictions."""

    id: int
    created_at: datetime
    channel: str
    model_version: str
    fraud_probability: float
    risk_level: str
    decision: str


class SampleResponse(BaseModel):
    """GET /sample: one application from the test months 6-7."""

    features: ApplicationFeatures


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    database: bool
