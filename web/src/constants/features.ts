// 30 个特征的分组和中文说明，和 src/fraud_detection/data/schema.py 保持一致（计划书 1.2、2.2）

export const FEATURE_LABELS: Record<string, string> = {
  income: "收入（分位数）",
  name_email_similarity: "姓名与邮箱的相似度",
  prev_address_months_count: "前一地址居住月数",
  current_address_months_count: "当前地址居住月数",
  customer_age: "年龄（按 10 岁分组）",
  days_since_request: "距离提交申请的天数",
  intended_balcon_amount: "计划存入金额",
  payment_type: "付款方式",
  zip_count_4w: "同一邮编 4 周内的申请数",
  velocity_6h: "过去 6 小时平均申请量",
  velocity_24h: "过去 24 小时平均申请量",
  velocity_4w: "过去 4 周平均申请量",
  bank_branch_count_8w: "同一网点 8 周内的申请数",
  date_of_birth_distinct_emails_4w: "同一生日 4 周内关联的邮箱数",
  employment_status: "就业状态",
  credit_risk_score: "内部信用分",
  email_is_free: "是否免费邮箱",
  housing_status: "住房状态",
  phone_home_valid: "家庭电话是否有效",
  phone_mobile_valid: "手机号是否有效",
  bank_months_count: "在前一家银行的月数",
  has_other_cards: "是否持有本行其他卡",
  proposed_credit_limit: "申请的信用额度",
  foreign_request: "是否来自境外",
  source: "申请渠道",
  session_length_in_minutes: "会话时长（分钟）",
  device_os: "操作系统",
  keep_alive_session: "是否保持登录",
  device_distinct_emails_8w: "同一设备 8 周内的邮箱数",
  device_fraud_count: "设备历史欺诈次数",
};

/** 柜员可以直接问顾客、或从申请表上看到的 10 项 */
export const TELLER_FEATURES = [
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
] as const;

/** 顾客答不上来可以留空的四项，系统按缺失处理 */
export const TELLER_OPTIONAL_FEATURES: readonly string[] = [
  "intended_balcon_amount",
  "current_address_months_count",
  "prev_address_months_count",
  "bank_months_count",
];

/** 由银行内部系统算出或查出的 20 项，页面上只读显示 */
export const SYSTEM_FEATURES = Object.keys(FEATURE_LABELS).filter(
  (f) => !(TELLER_FEATURES as readonly string[]).includes(f),
);

/** 类别特征的取值（数据集为了保护隐私，大部分换成了代码） */
export const CATEGORY_OPTIONS: Record<string, string[]> = {
  payment_type: ["AA", "AB", "AC", "AD", "AE"],
  employment_status: ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
  housing_status: ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
};

export const INCOME_OPTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
export const AGE_OPTIONS = [10, 20, 30, 40, 50, 60, 70, 80, 90];

/** 0 / 1 的「是 / 否」特征，只读显示时写成 是 / 否 */
export const BINARY_FEATURES = new Set([
  "email_is_free",
  "phone_home_valid",
  "phone_mobile_valid",
  "has_other_cards",
  "foreign_request",
  "keep_alive_session",
]);

/** 用负数（-1 或任意负值）表示缺失的特征 */
export const NEGATIVE_AS_MISSING = new Set([
  "intended_balcon_amount",
  "prev_address_months_count",
  "bank_months_count",
  "current_address_months_count",
  "session_length_in_minutes",
  "device_distinct_emails_8w",
]);
