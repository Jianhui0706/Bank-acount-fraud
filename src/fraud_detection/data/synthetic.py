"""按真实数据结构造的「假数据」，只用于单元测试和本地开发。

列名、类型、取值范围、缺失的写法（-1 和任意负值）、月份都和 Base.csv 一样，
但数值是随机生成的，**不能用来得出任何结论**。真实结果只来自 data/ 下的 Base.csv。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.data.schema import BASE_COLUMNS, CATEGORY_VALUES


def make_fake_applications(
    n_rows: int = 2_000, fraud_rate: float = 0.05, seed: int = 0
) -> pd.DataFrame:
    """生成 n_rows 条假申请，32 列，和 Base.csv 的列顺序一致。

    fraud_rate 默认比真实的 1.10% 高，是为了小样本里也有足够的欺诈样本跑测试。
    欺诈样本被故意做得更容易缺失、信用分更高，让模型在测试里有东西可学。
    """
    rng = np.random.default_rng(seed)
    n = n_rows
    fraud = rng.random(n) < fraud_rate

    def missing_mask(p_normal: float, p_fraud: float) -> np.ndarray:
        p = np.where(fraud, p_fraud, p_normal)
        return rng.random(n) < p

    def ints(low: int, high: int) -> np.ndarray:
        return rng.integers(low, high + 1, n)

    df = pd.DataFrame(
        {
            "fraud_bool": fraud.astype(int),
            "income": rng.choice(np.round(np.arange(0.1, 1.0, 0.1), 1), n),
            "name_email_similarity": rng.random(n),
            "prev_address_months_count": np.where(missing_mask(0.70, 0.90), -1, ints(5, 380)),
            "current_address_months_count": np.where(missing_mask(0.005, 0.001), -1, ints(0, 420)),
            "customer_age": rng.choice(np.arange(10, 100, 10), n),
            "days_since_request": rng.exponential(1.0, n),
            "intended_balcon_amount": np.where(
                missing_mask(0.74, 0.88), -rng.uniform(1e-5, 15.5, n), rng.uniform(0, 112, n)
            ),
            "payment_type": rng.choice(CATEGORY_VALUES["payment_type"], n),
            "zip_count_4w": ints(1, 6700),
            "velocity_6h": np.where(
                rng.random(n) < 0.002, -rng.uniform(1, 170, n), rng.uniform(0, 16_700, n)
            ),
            "velocity_24h": rng.uniform(1_300, 9_500, n),
            "velocity_4w": rng.uniform(2_800, 7_000, n),
            "bank_branch_count_8w": ints(0, 2_400),
            "date_of_birth_distinct_emails_4w": ints(0, 39),
            "employment_status": rng.choice(CATEGORY_VALUES["employment_status"], n),
            "credit_risk_score": np.where(fraud, ints(50, 390), ints(-170, 300)),
            "email_is_free": ints(0, 1),
            "housing_status": rng.choice(CATEGORY_VALUES["housing_status"], n),
            "phone_home_valid": ints(0, 1),
            "phone_mobile_valid": ints(0, 1),
            "bank_months_count": np.where(missing_mask(0.25, 0.38), -1, ints(0, 32)),
            "has_other_cards": ints(0, 1),
            "proposed_credit_limit": rng.choice([200, 500, 1000, 1500, 2000], n),
            "foreign_request": ints(0, 1),
            "source": rng.choice(CATEGORY_VALUES["source"], n),
            "session_length_in_minutes": np.where(
                missing_mask(0.002, 0.002), -1.0, rng.uniform(0, 85, n)
            ),
            "device_os": rng.choice(CATEGORY_VALUES["device_os"], n),
            "keep_alive_session": ints(0, 1),
            "device_distinct_emails_8w": np.where(missing_mask(0.0004, 0.0004), -1, ints(0, 2)),
            "device_fraud_count": np.zeros(n, dtype=int),
            "month": np.sort(ints(0, 7)),
        }
    )
    return df[BASE_COLUMNS]
