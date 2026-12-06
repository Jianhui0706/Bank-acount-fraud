// 模型效果展示页：风控主管用（用户故事 5、6）
import { useEffect, useState } from "react";
import { Alert, Card, Col, Descriptions, Row, Spin, Typography } from "antd";
import { getModelInfo } from "../api/client";
import type { ModelInfo } from "../api/types";
import FairnessChart from "../components/FairnessChart";
import ModelComparisonTable from "../components/ModelComparisonTable";
import ShapImportanceChart from "../components/ShapImportanceChart";
import ThresholdPanel from "../components/ThresholdPanel";
import { pct } from "../components/format";

export default function ModelPerformance() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getModelInfo().then(setInfo).catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <Alert type="error" showIcon title="读取模型信息失败" description={error} />;
  if (!info) return <Spin size="large" style={{ display: "block", marginTop: 80 }} />;

  return (
    <>
      <Typography.Title level={3}>模型效果展示</Typography.Title>
      <Descriptions size="small" column={4} style={{ marginBottom: 16 }}>
        <Descriptions.Item label="上线模型">{info.best_model_display_name}</Descriptions.Item>
        <Descriptions.Item label="模型版本">{info.model_version}</Descriptions.Item>
        <Descriptions.Item label="训练数据">
          0–5 月 {info.data.n_train.toLocaleString()} 条，欺诈 {pct(info.data.train_fraud_rate, 2)}
        </Descriptions.Item>
        <Descriptions.Item label="测试数据">
          6–7 月 {info.data.n_test.toLocaleString()} 条，欺诈 {pct(info.data.test_fraud_rate, 2)}
        </Descriptions.Item>
      </Descriptions>

      <Card title="三种模型对比" style={{ marginBottom: 16 }}>
        <ModelComparisonTable models={info.models} bestModel={info.best_model} />
        <Typography.Paragraph type="secondary" style={{ marginTop: 8, marginBottom: 0 }}>
          选模型只看交叉验证：{info.selection_rule}。测试集只评估一次。
        </Typography.Paragraph>
      </Card>

      <Card title="风险阈值：召回率和误报率怎么取舍" style={{ marginBottom: 16 }}>
        <ThresholdPanel curve={info.threshold_curve} thresholds={info.thresholds} />
      </Card>

      <Row gutter={16}>
        <Col xs={24} lg={14}>
          <Card title="模型主要看什么（SHAP 特征重要性）">
            <ShapImportanceChart items={info.shap_importance} />
          </Card>
        </Col>
        <Col xs={24} lg={10}>
          <Card title="不同年龄组的误报率">
            <FairnessChart fairness={info.fairness} />
          </Card>
        </Col>
      </Row>
    </>
  );
}
