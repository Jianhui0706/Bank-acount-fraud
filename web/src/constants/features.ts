// Groups and labels of the 30 features, kept in line with src/fraud_detection/data/schema.py

export const FEATURE_LABELS: Record<string, string> = {
  income: "Income (quantile)",
  name_email_similarity: "Name-email similarity",
  prev_address_months_count: "Months at previous address",
  current_address_months_count: "Months at current address",
  customer_age: "Age (10-year groups)",
  days_since_request: "Days since application",
  intended_balcon_amount: "Intended transfer amount",
  payment_type: "Payment type",
  zip_count_4w: "Applications from same postcode (4 weeks)",
  velocity_6h: "Application rate, last 6 hours",
  velocity_24h: "Application rate, last 24 hours",
  velocity_4w: "Application rate, last 4 weeks",
  bank_branch_count_8w: "Applications at same branch (8 weeks)",
  date_of_birth_distinct_emails_4w: "Emails with same birth date (4 weeks)",
  employment_status: "Employment status",
  credit_risk_score: "Internal credit risk score",
  email_is_free: "Free email provider",
  housing_status: "Housing status",
  phone_home_valid: "Home phone valid",
  phone_mobile_valid: "Mobile phone valid",
  bank_months_count: "Months with previous bank",
  has_other_cards: "Has other cards from this bank",
  proposed_credit_limit: "Proposed credit limit",
  foreign_request: "Request from abroad",
  source: "Application source",
  session_length_in_minutes: "Session length (minutes)",
  device_os: "Operating system",
  keep_alive_session: "Stayed logged in",
  device_distinct_emails_8w: "Emails on same device (8 weeks)",
  device_fraud_count: "Past fraud on this device",
};

/** 10 items the teller can ask the customer or read from the application form */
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

/** Four items the customer may not know; blank means missing */
export const TELLER_OPTIONAL_FEATURES: readonly string[] = [
  "intended_balcon_amount",
  "current_address_months_count",
  "prev_address_months_count",
  "bank_months_count",
];

/** 20 items computed or looked up by the bank's systems, read-only on the page */
export const SYSTEM_FEATURES = Object.keys(FEATURE_LABELS).filter(
  (f) => !(TELLER_FEATURES as readonly string[]).includes(f),
);

/** Values of the categorical features (mostly anonymised codes in the dataset) */
export const CATEGORY_OPTIONS: Record<string, string[]> = {
  payment_type: ["AA", "AB", "AC", "AD", "AE"],
  employment_status: ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
  housing_status: ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
};

export const INCOME_OPTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
export const AGE_OPTIONS = [10, 20, 30, 40, 50, 60, 70, 80, 90];

/** 0 / 1 features, shown as Yes / No */
export const BINARY_FEATURES = new Set([
  "email_is_free",
  "phone_home_valid",
  "phone_mobile_valid",
  "has_other_cards",
  "foreign_request",
  "keep_alive_session",
]);

/** Features that use negative numbers for missing values */
export const NEGATIVE_AS_MISSING = new Set([
  "intended_balcon_amount",
  "prev_address_months_count",
  "bank_months_count",
  "current_address_months_count",
  "session_length_in_minutes",
  "device_distinct_emails_8w",
]);
