// 和后端 api/app/schemas.py、models/model_info.json 对应的类型

export type Channel = "柜台" | "线上";
export type RiskLevel = "低" | "中" | "高";
export type Decision = "通过" | "转人工复核" | "暂不通过";

/** 一条申请的 30 个特征。柜员可以留空的三项允许 null。 */
export type ApplicationFeatures = Record<string, number | string | null>;

export interface Reason {
  feature: string;
  label: string;
  value: number | string | null;
  shap: number;
  direction: "升高风险" | "降低风险";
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
  shap_importance: { feature: string; label_zh: string; mean_abs_shap: number }[];
  fairness: {
    threshold: number;
    groups: FairnessGroup[];
    fpr_ratio: number;
    ratio_definition: string;
  };
}
