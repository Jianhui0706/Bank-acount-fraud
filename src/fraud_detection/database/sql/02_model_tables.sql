-- 建模阶段加的 3 张表（报告 2.5、2.6）：模型版本、模型指标、预测记录。

-- 每训练一次，三种模型各写一行
CREATE TABLE IF NOT EXISTS model_version (
  model_version VARCHAR(50) NOT NULL COMMENT '例：xgboost-20261228-1830',
  model_name VARCHAR(50) NOT NULL,
  display_name VARCHAR(50) NOT NULL,
  is_best TINYINT NOT NULL COMMENT '1 = 这次训练选出来、后端在用的模型',
  trained_at DATETIME NOT NULL,
  params JSON NOT NULL COMMENT '超参数',
  medium_threshold DOUBLE NOT NULL COMMENT '分数 >= 这条线为中风险',
  high_threshold DOUBLE NOT NULL COMMENT '分数 >= 这条线为高风险',
  PRIMARY KEY (model_version)
);

-- 一行 = 一个模型在一份数据上的指标：每一折、测试集、另外 5 个数据集
CREATE TABLE IF NOT EXISTS model_metric (
  model_metric_id BIGINT NOT NULL AUTO_INCREMENT,
  model_version VARCHAR(50) NOT NULL,
  dataset VARCHAR(50) NOT NULL COMMENT 'Base 或 Variant I-V',
  stage VARCHAR(50) NOT NULL COMMENT 'cv = 0-5 月交叉验证, test = 6-7 月',
  fold TINYINT NOT NULL COMMENT '第几折 1-4；0 = 4 折平均，或测试集整体',
  recall_at_5fpr DOUBLE NOT NULL,
  pr_auc DOUBLE NOT NULL,
  recall_at_high_threshold DOUBLE NULL COMMENT '用高风险线时的召回率',
  fpr_at_high_threshold DOUBLE NULL COMMENT '用高风险线时的误报率',
  fpr_age_under_50 DOUBLE NULL,
  fpr_age_50_plus DOUBLE NULL,
  PRIMARY KEY (model_metric_id),
  UNIQUE KEY uq_model_metric (model_version, dataset, stage, fold),
  CONSTRAINT fk_model_metric_version FOREIGN KEY (model_version) REFERENCES model_version (model_version)
);

-- 每做一次风险评估写入一条
CREATE TABLE IF NOT EXISTS predictions (
  id BIGINT NOT NULL AUTO_INCREMENT COMMENT '评估编号',
  application_id BIGINT NULL COMMENT '对应的历史申请；新顾客为空',
  created_at DATETIME(6) NOT NULL COMMENT '评估时间（UTC）',
  channel VARCHAR(50) NOT NULL COMMENT '渠道：柜台 / 线上',
  model_version VARCHAR(50) NOT NULL COMMENT '使用的模型版本',
  features JSON NOT NULL COMMENT '这位顾客的 30 个特征',
  fraud_probability DECIMAL(6, 5) NOT NULL COMMENT '风险概率',
  risk_level VARCHAR(50) NOT NULL COMMENT '低 / 中 / 高',
  decision VARCHAR(50) NOT NULL COMMENT '通过 / 转人工复核 / 暂不通过',
  top_reasons JSON NOT NULL COMMENT '前 5 个风险原因（SHAP）',
  PRIMARY KEY (id),
  KEY idx_predictions_created_at (created_at),
  KEY idx_predictions_risk_level (risk_level),
  CONSTRAINT fk_predictions_application FOREIGN KEY (application_id) REFERENCES fact_application (application_id)
);
