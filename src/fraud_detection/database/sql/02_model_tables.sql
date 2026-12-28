-- 3 tables added at the modelling stage: model versions, model metrics, prediction records.

-- Every training run writes one row per model
CREATE TABLE IF NOT EXISTS model_version (
  model_version VARCHAR(50) NOT NULL COMMENT 'Example: xgboost-20261228-1830',
  model_name VARCHAR(50) NOT NULL,
  display_name VARCHAR(50) NOT NULL,
  is_best TINYINT NOT NULL COMMENT '1 = selected in this run and used by the backend',
  trained_at DATETIME NOT NULL,
  params JSON NOT NULL COMMENT 'Hyperparameters',
  medium_threshold DOUBLE NOT NULL COMMENT 'Score >= this line is medium risk',
  high_threshold DOUBLE NOT NULL COMMENT 'Score >= this line is high risk',
  PRIMARY KEY (model_version)
);

-- One row = metrics of one model on one set of data: each fold, the test set, the other 5 datasets
CREATE TABLE IF NOT EXISTS model_metric (
  model_metric_id BIGINT NOT NULL AUTO_INCREMENT,
  model_version VARCHAR(50) NOT NULL,
  dataset VARCHAR(50) NOT NULL COMMENT 'Base or Variant I-V',
  stage VARCHAR(50) NOT NULL COMMENT 'cv = cross-validation on months 0-5, test = months 6-7',
  fold TINYINT NOT NULL COMMENT 'Fold 1-4, or 0 = mean of the 4 folds / whole test set',
  recall_at_5fpr DOUBLE NOT NULL,
  pr_auc DOUBLE NOT NULL,
  recall_at_high_threshold DOUBLE NULL COMMENT 'Recall at the high-risk line',
  fpr_at_high_threshold DOUBLE NULL COMMENT 'False positive rate at the high-risk line',
  fpr_age_under_50 DOUBLE NULL,
  fpr_age_50_plus DOUBLE NULL,
  PRIMARY KEY (model_metric_id),
  UNIQUE KEY uq_model_metric (model_version, dataset, stage, fold),
  CONSTRAINT fk_model_metric_version FOREIGN KEY (model_version) REFERENCES model_version (model_version)
);

-- One row for every risk assessment
CREATE TABLE IF NOT EXISTS predictions (
  id BIGINT NOT NULL AUTO_INCREMENT COMMENT 'Assessment number',
  application_id BIGINT NULL COMMENT 'Matching past application, empty for a new customer',
  created_at DATETIME(6) NOT NULL COMMENT 'Time of the assessment (UTC)',
  channel VARCHAR(50) NOT NULL COMMENT 'Branch / Online',
  model_version VARCHAR(50) NOT NULL COMMENT 'Model version used',
  features JSON NOT NULL COMMENT 'The 30 features of this customer',
  fraud_probability DECIMAL(6, 5) NOT NULL COMMENT 'Risk score',
  risk_level VARCHAR(50) NOT NULL COMMENT 'Low / Medium / High',
  decision VARCHAR(50) NOT NULL COMMENT 'Approve / Manual review / Decline for now',
  top_reasons JSON NOT NULL COMMENT 'Top 5 risk reasons (SHAP)',
  PRIMARY KEY (id),
  KEY idx_predictions_created_at (created_at),
  KEY idx_predictions_risk_level (risk_level),
  CONSTRAINT fk_predictions_application FOREIGN KEY (application_id) REFERENCES fact_application (application_id)
);
