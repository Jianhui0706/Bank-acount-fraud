-- 星型模型（报告 2.5）：1 张事实表 + 6 张维度表。
-- 表和列与报告里的 ERD（schema_mysql_v3_star.sql）完全一致，只加了 IF NOT EXISTS，重复运行不报错。
-- 数据库名由 DATABASE_URL 决定（默认 bank_fraud），所以这里不写 CREATE SCHEMA / USE。

-- ---------- 6 张维度表 ----------
CREATE TABLE IF NOT EXISTS dim_month (
  month_id TINYINT NOT NULL COMMENT '申请月份 0-7，直接用原始数据里的 month',
  split VARCHAR(50) NOT NULL COMMENT 'train = 0-5 月, test = 6-7 月',
  PRIMARY KEY (month_id)
);

CREATE TABLE IF NOT EXISTS dim_employment_status (
  employment_status_id TINYINT NOT NULL AUTO_INCREMENT,
  code VARCHAR(50) NOT NULL,
  PRIMARY KEY (employment_status_id),
  UNIQUE KEY uq_dim_employment_status_code (code)
);

CREATE TABLE IF NOT EXISTS dim_housing_status (
  housing_status_id TINYINT NOT NULL AUTO_INCREMENT,
  code VARCHAR(50) NOT NULL,
  PRIMARY KEY (housing_status_id),
  UNIQUE KEY uq_dim_housing_status_code (code)
);

CREATE TABLE IF NOT EXISTS dim_payment_type (
  payment_type_id TINYINT NOT NULL AUTO_INCREMENT,
  code VARCHAR(50) NOT NULL,
  PRIMARY KEY (payment_type_id),
  UNIQUE KEY uq_dim_payment_type_code (code)
);

CREATE TABLE IF NOT EXISTS dim_device_os (
  device_os_id TINYINT NOT NULL AUTO_INCREMENT,
  name VARCHAR(50) NOT NULL,
  PRIMARY KEY (device_os_id),
  UNIQUE KEY uq_dim_device_os_name (name)
);

CREATE TABLE IF NOT EXISTS dim_source (
  source_id TINYINT NOT NULL AUTO_INCREMENT,
  name VARCHAR(50) NOT NULL,
  PRIMARY KEY (source_id),
  UNIQUE KEY uq_dim_source_name (name)
);

-- ---------- 事实表：一行 = 一条开户申请 ----------
CREATE TABLE IF NOT EXISTS fact_application (
  -- 主键和标签
  application_id BIGINT NOT NULL AUTO_INCREMENT,
  fraud_bool TINYINT NOT NULL COMMENT '1 = 欺诈, 0 = 正常',
  -- 外键：指向 6 张维度表
  month_id TINYINT NOT NULL,
  employment_status_id TINYINT NOT NULL,
  housing_status_id TINYINT NOT NULL,
  payment_type_id TINYINT NOT NULL,
  device_os_id TINYINT NOT NULL,
  source_id TINYINT NOT NULL,
  -- 原始数值特征（25 个）
  income DOUBLE NOT NULL,
  customer_age INT NOT NULL,
  credit_risk_score INT NOT NULL,
  proposed_credit_limit DOUBLE NOT NULL,
  has_other_cards TINYINT NOT NULL,
  intended_balcon_amount DOUBLE NULL,
  bank_months_count INT NULL,
  bank_branch_count_8w INT NOT NULL,
  prev_address_months_count INT NULL,
  current_address_months_count INT NULL,
  zip_count_4w INT NOT NULL,
  phone_home_valid TINYINT NOT NULL,
  phone_mobile_valid TINYINT NOT NULL,
  name_email_similarity DOUBLE NOT NULL,
  email_is_free TINYINT NOT NULL,
  date_of_birth_distinct_emails_4w INT NOT NULL,
  velocity_6h DOUBLE NOT NULL,
  velocity_24h DOUBLE NOT NULL,
  velocity_4w DOUBLE NOT NULL,
  days_since_request DOUBLE NOT NULL,
  session_length_in_minutes DOUBLE NULL,
  keep_alive_session TINYINT NOT NULL,
  device_distinct_emails_8w INT NULL,
  device_fraud_count INT NOT NULL COMMENT '原始数据里全部为 0，建模时不用',
  foreign_request TINYINT NOT NULL,
  -- 是否缺失特征（6 个）
  intended_balcon_amount_is_missing TINYINT NOT NULL,
  prev_address_months_count_is_missing TINYINT NOT NULL,
  bank_months_count_is_missing TINYINT NOT NULL,
  current_address_months_count_is_missing TINYINT NOT NULL,
  session_length_in_minutes_is_missing TINYINT NOT NULL,
  device_distinct_emails_8w_is_missing TINYINT NOT NULL,
  -- 新特征（5 个）
  velocity_ratio DOUBLE NULL,
  limit_income_ratio DOUBLE NULL,
  addr_total_months INT NULL,
  phone_valid_count TINYINT NOT NULL,
  email_risk DOUBLE NOT NULL,
  -- 主键、外键
  PRIMARY KEY (application_id),
  CONSTRAINT fk_fact_dim_month FOREIGN KEY (month_id) REFERENCES dim_month (month_id),
  CONSTRAINT fk_fact_dim_employment_status FOREIGN KEY (employment_status_id) REFERENCES dim_employment_status (employment_status_id),
  CONSTRAINT fk_fact_dim_housing_status FOREIGN KEY (housing_status_id) REFERENCES dim_housing_status (housing_status_id),
  CONSTRAINT fk_fact_dim_payment_type FOREIGN KEY (payment_type_id) REFERENCES dim_payment_type (payment_type_id),
  CONSTRAINT fk_fact_dim_device_os FOREIGN KEY (device_os_id) REFERENCES dim_device_os (device_os_id),
  CONSTRAINT fk_fact_dim_source FOREIGN KEY (source_id) REFERENCES dim_source (source_id)
);

-- ---------- 维度表的固定内容（id 写死，重复运行时跳过已有的行） ----------
INSERT IGNORE INTO dim_month (month_id, split) VALUES (0, 'train'), (1, 'train'), (2, 'train'), (3, 'train'), (4, 'train'), (5, 'train'), (6, 'test'), (7, 'test');
INSERT IGNORE INTO dim_employment_status (employment_status_id, code) VALUES (1, 'CA'), (2, 'CB'), (3, 'CC'), (4, 'CD'), (5, 'CE'), (6, 'CF'), (7, 'CG');
INSERT IGNORE INTO dim_housing_status (housing_status_id, code) VALUES (1, 'BA'), (2, 'BB'), (3, 'BC'), (4, 'BD'), (5, 'BE'), (6, 'BF'), (7, 'BG');
INSERT IGNORE INTO dim_payment_type (payment_type_id, code) VALUES (1, 'AA'), (2, 'AB'), (3, 'AC'), (4, 'AD'), (5, 'AE');
INSERT IGNORE INTO dim_device_os (device_os_id, name) VALUES (1, 'linux'), (2, 'macintosh'), (3, 'other'), (4, 'windows'), (5, 'x11');
INSERT IGNORE INTO dim_source (source_id, name) VALUES (1, 'INTERNET'), (2, 'TELEAPP');
