-- 计划书 2.4：只有一张表 predictions，每次风险评估写入一条
CREATE TABLE IF NOT EXISTS predictions (
    id                BIGSERIAL PRIMARY KEY,            -- 评估编号，数据库自动加 1
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(), -- 评估时间
    channel           TEXT NOT NULL,                    -- 渠道：柜台 / 线上
    model_version     TEXT NOT NULL,                    -- 使用的模型版本
    features          JSONB NOT NULL,                   -- 这位顾客的 30 个特征
    fraud_probability NUMERIC(6, 5) NOT NULL,           -- 风险概率
    risk_level        TEXT NOT NULL,                    -- 低 / 中 / 高
    decision          TEXT NOT NULL,                    -- 通过 / 转人工复核 / 暂不通过
    top_reasons       JSONB NOT NULL                    -- 前 5 个风险原因（SHAP）
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_risk_level ON predictions (risk_level);
