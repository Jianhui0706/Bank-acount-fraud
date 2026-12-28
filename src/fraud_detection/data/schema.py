"""数据的结构：有哪些列、每个特征属于哪一类（计划书 1.2、2.2）。

其他模块都从这里取特征清单，不在各处手写列名。
"""

from __future__ import annotations

# ---------- 标签和月份 ----------
TARGET = "fraud_bool"  # 1 = 欺诈，0 = 正常
MONTH = "month"  # 0–7，只用来划分训练和验证数据，不作为特征

# ---------- 30 个特征（按 Base.csv 里的列顺序） ----------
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

# Base.csv 的 32 列 = 30 个特征 + 标签 + 月份
BASE_COLUMNS: list[str] = [TARGET, *RAW_FEATURES, MONTH]

# Variant III 和 V 多出的两列，预测前去掉（第五部分 5.2）
VARIANT_EXTRA_COLUMNS: list[str] = ["x1", "x2"]

# ---------- 5 个类别特征（存的是文字代码） ----------
CATEGORY_VALUES: dict[str, list[str]] = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}
CATEGORICAL_FEATURES: list[str] = list(CATEGORY_VALUES)

# ---------- 6 个「是 / 否」特征（只有 0 和 1，不需要编码） ----------
BINARY_FEATURES: list[str] = [
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
]

# ---------- 其余 19 个是数值特征 ----------
NUMERIC_FEATURES: list[str] = [
    f for f in RAW_FEATURES if f not in CATEGORICAL_FEATURES and f not in BINARY_FEATURES
]

# ---------- 6 个用负数表示缺失的特征（3.1.1） ----------
# 5 个用 -1，intended_balcon_amount 用任意负值
NEGATIVE_AS_MISSING: list[str] = [
    "intended_balcon_amount",
    "prev_address_months_count",
    "bank_months_count",
    "current_address_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
MISSING_INDICATOR_SUFFIX = "_is_missing"

# ---------- 负值不是缺失的两个特征（3.1.2） ----------
KEEP_NEGATIVE = "credit_risk_score"  # 本来就可以为负的风险分，保留原值
CLIP_AT_ZERO = "velocity_6h"  # 速度不该为负，截断到 0

# ---------- 常数特征（3.1.1），删除 ----------
CONSTANT_FEATURES: list[str] = ["device_fraud_count"]

# ---------- 顾客风险评估页：谁提供哪些特征（2.2） ----------
# 柜员可以直接问顾客、或从申请表上看到的 10 项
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
# 这四项顾客答不上来可以留空，系统按缺失处理
TELLER_OPTIONAL_FEATURES: list[str] = [
    "intended_balcon_amount",
    "current_address_months_count",
    "prev_address_months_count",
    "bank_months_count",
]
# 由银行内部系统算出或查出的 20 项，页面上只读显示
SYSTEM_FEATURES: list[str] = [f for f in RAW_FEATURES if f not in TELLER_FEATURES]

# ---------- 中文说明（1.2 的表），用于页面和风险原因 ----------
FEATURE_LABELS_ZH: dict[str, str] = {
    "income": "收入（分位数）",
    "name_email_similarity": "姓名与邮箱的相似度",
    "prev_address_months_count": "前一地址居住月数",
    "current_address_months_count": "当前地址居住月数",
    "customer_age": "年龄（按 10 岁分组）",
    "days_since_request": "距离提交申请的天数",
    "intended_balcon_amount": "计划存入金额",
    "payment_type": "付款方式",
    "zip_count_4w": "同一邮编 4 周内的申请数",
    "velocity_6h": "过去 6 小时平均申请量",
    "velocity_24h": "过去 24 小时平均申请量",
    "velocity_4w": "过去 4 周平均申请量",
    "bank_branch_count_8w": "同一网点 8 周内的申请数",
    "date_of_birth_distinct_emails_4w": "同一生日 4 周内关联的邮箱数",
    "employment_status": "就业状态",
    "credit_risk_score": "内部信用分",
    "email_is_free": "是否免费邮箱",
    "housing_status": "住房状态",
    "phone_home_valid": "家庭电话是否有效",
    "phone_mobile_valid": "手机号是否有效",
    "bank_months_count": "在前一家银行的月数",
    "has_other_cards": "是否持有本行其他卡",
    "proposed_credit_limit": "申请的信用额度",
    "foreign_request": "是否来自境外",
    "source": "申请渠道",
    "session_length_in_minutes": "会话时长（分钟）",
    "device_os": "操作系统",
    "keep_alive_session": "是否保持登录",
    "device_distinct_emails_8w": "同一设备 8 周内的邮箱数",
    "device_fraud_count": "设备历史欺诈次数",
}


def missing_indicator_name(feature: str) -> str:
    """「是否缺失」特征的列名，例如 prev_address_months_count_is_missing。"""
    return f"{feature}{MISSING_INDICATOR_SUFFIX}"


def _check() -> None:
    assert len(RAW_FEATURES) == 30
    assert len(BASE_COLUMNS) == 32
    assert len(CATEGORICAL_FEATURES) == 5
    assert len(BINARY_FEATURES) == 6
    assert len(NUMERIC_FEATURES) == 19
    assert len(TELLER_FEATURES) == 10
    assert len(SYSTEM_FEATURES) == 20
    assert set(FEATURE_LABELS_ZH) == set(RAW_FEATURES)


_check()
