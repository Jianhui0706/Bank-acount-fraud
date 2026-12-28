// Types matching api/app/schemas.py and models/model_info.json in the backend

export type Channel = "Branch" | "Online";
export type RiskLevel = "Low" | "Medium" | "High";
export type Decision = "Approve" | "Manual review" | "Decline for now";

/** The 30 features of one application. The four items a teller may leave blank accept null. */
export type ApplicationFeatures = Record<string, number | string | null>;

export interface Reason {
  feature: string;
  label: string;
  value: number | string | null;
  shap: number;
  direction: "Raises risk" | "Lowers risk";
}

export interface PredictResponse {
  id: number;
  created_at: string;
  channel: Channel;
  model_version: string;
  fraud_probability: number;
  risk_level: RiskLevel;
  decision: Decision;
  top_reasons: Reason[];
}

export interface PredictionRecord {
  id: number;
  created_at: string;
  channel: string;
  model_version: string;
  fraud_probability: number;
  risk_level: RiskLevel;
  decision: Decision;
}

export interface ModelResult {
  name: string;
  display_name: string;
  params: Record<string, unknown>;
  cv: {
    recall_at_5fpr: number;
    pr_auc: number;
    folds: { fold: number; valid_month: number; recall_at_5fpr: number; pr_auc: number }[];
  };
  test: {
    recall_at_5fpr: number;
    pr_auc: number;
    recall_at_high_threshold: number;
    fpr_at_high_threshold: number;
  };
}

export interface Thresholds {
  medium: number;
  high: number;
  medium_fpr: number;
  high_fpr: number;
}

export interface CurvePoint {
  threshold: number;
  recall: number;
  fpr: number;
  precision: number;
  flagged_share: number;
}

export interface FairnessGroup {
  group: string;
  n: number;
  n_negative: number;
  false_positives: number;
  fpr: number;
}

export interface ModelInfo {
  model_version: string;
  trained_at: string;
  best_model: string;
  best_model_display_name: string;
  selection_rule: string;
  data: {
    train_months: number[];
    test_months: number[];
    n_train: number;
    n_test: number;
    train_fraud_rate: number;
    test_fraud_rate: number;
  };
  models: ModelResult[];
  thresholds: Thresholds;
  threshold_curve: CurvePoint[];
  shap_importance: { feature: string; label: string; mean_abs_shap: number }[];
  fairness: {
    threshold: number;
    groups: FairnessGroup[];
    fpr_ratio: number;
    ratio_definition: string;
  };
}
