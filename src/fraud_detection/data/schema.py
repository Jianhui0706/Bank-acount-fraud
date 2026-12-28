"""Structure of the data: which columns exist and which group each feature belongs to.

Every other module takes its feature lists from here instead of typing column names again.
"""

from __future__ import annotations

# ---------- Label and month ----------
TARGET = "fraud_bool"  # 1 = fraud, 0 = genuine
MONTH = "month"  # 0-7, only used to split the data, never as a feature

# ---------- 30 features (in the column order of Base.csv) ----------
RAW_FEATURES: list[str] = [
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "payment_type",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "employment_status",
    "credit_risk_score",
    "email_is_free",
    "housing_status",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "source",
    "session_length_in_minutes",
    "device_os",
    "keep_alive_session",
    "device_distinct_emails_8w",
    "device_fraud_count",
]

# The 32 columns of Base.csv = 30 features + label + month
BASE_COLUMNS: list[str] = [TARGET, *RAW_FEATURES, MONTH]

# Extra columns in Variant III and V, dropped before prediction
VARIANT_EXTRA_COLUMNS: list[str] = ["x1", "x2"]

# ---------- 5 categorical features (stored as text codes) ----------
CATEGORY_VALUES: dict[str, list[str]] = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}
CATEGORICAL_FEATURES: list[str] = list(CATEGORY_VALUES)

# ---------- 6 yes / no features (only 0 and 1, no encoding needed) ----------
BINARY_FEATURES: list[str] = [
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
]

# ---------- The other 19 are numeric ----------
NUMERIC_FEATURES: list[str] = [
    f for f in RAW_FEATURES if f not in CATEGORICAL_FEATURES and f not in BINARY_FEATURES
]

# ---------- 6 features that use negative numbers for missing values ----------
# 5 use -1, intended_balcon_amount uses any negative value
NEGATIVE_AS_MISSING: list[str] = [
    "intended_balcon_amount",
    "prev_address_months_count",
    "bank_months_count",
    "current_address_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
MISSING_INDICATOR_SUFFIX = "_is_missing"

# ---------- 2 features whose negative values do not mean missing ----------
KEEP_NEGATIVE = "credit_risk_score"  # a score that can be negative, kept as it is
CLIP_AT_ZERO = "velocity_6h"  # a speed cannot be negative, capped at 0

# ---------- Constant feature, dropped ----------
CONSTANT_FEATURES: list[str] = ["device_fraud_count"]

# ---------- Risk assessment page: who provides which feature ----------
# 10 items the teller can ask the customer or read from the application form
TELLER_FEATURES: list[str] = [
    "income",
    "customer_age",
    "employment_status",
    "housing_status",
    "proposed_credit_limit",
    "payment_type",
    "intended_balcon_amount",
    "current_address_months_count",
    "prev_address_months_count",
    "bank_months_count",
]
# The customer may not know these four; they can be left blank and count as missing
TELLER_OPTIONAL_FEATURES: list[str] = [
    "intended_balcon_amount",
    "current_address_months_count",
    "prev_address_months_count",
    "bank_months_count",
]
# 20 items computed or looked up by the bank's systems, read-only on the page
SYSTEM_FEATURES: list[str] = [f for f in RAW_FEATURES if f not in TELLER_FEATURES]

# ---------- Readable labels, used on the page, in charts and in the risk reasons ----------
FEATURE_LABELS: dict[str, str] = {
    "income": "Income (quantile)",
    "name_email_similarity": "Name-email similarity",
    "prev_address_months_count": "Months at previous address",
    "current_address_months_count": "Months at current address",
    "customer_age": "Age (10-year groups)",
    "days_since_request": "Days since application",
    "intended_balcon_amount": "Intended transfer amount",
    "payment_type": "Payment type",
    "zip_count_4w": "Applications from same postcode (4 weeks)",
    "velocity_6h": "Application rate, last 6 hours",
    "velocity_24h": "Application rate, last 24 hours",
    "velocity_4w": "Application rate, last 4 weeks",
    "bank_branch_count_8w": "Applications at same branch (8 weeks)",
    "date_of_birth_distinct_emails_4w": "Emails with same birth date (4 weeks)",
    "employment_status": "Employment status",
    "credit_risk_score": "Internal credit risk score",
    "email_is_free": "Free email provider",
    "housing_status": "Housing status",
    "phone_home_valid": "Home phone valid",
    "phone_mobile_valid": "Mobile phone valid",
    "bank_months_count": "Months with previous bank",
    "has_other_cards": "Has other cards from this bank",
    "proposed_credit_limit": "Proposed credit limit",
    "foreign_request": "Request from abroad",
    "source": "Application source",
    "session_length_in_minutes": "Session length (minutes)",
    "device_os": "Operating system",
    "keep_alive_session": "Stayed logged in",
    "device_distinct_emails_8w": "Emails on same device (8 weeks)",
    "device_fraud_count": "Past fraud on this device",
}


def missing_indicator_name(feature: str) -> str:
    """Name of the "is missing" feature, e.g. prev_address_months_count_is_missing."""
    return f"{feature}{MISSING_INDICATOR_SUFFIX}"


def _check() -> None:
    assert len(RAW_FEATURES) == 30
    assert len(BASE_COLUMNS) == 32
    assert len(CATEGORICAL_FEATURES) == 5
    assert len(BINARY_FEATURES) == 6
    assert len(NUMERIC_FEATURES) == 19
    assert len(TELLER_FEATURES) == 10
    assert len(SYSTEM_FEATURES) == 20
    assert set(FEATURE_LABELS) == set(RAW_FEATURES)


_check()
