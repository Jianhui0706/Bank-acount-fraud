// Model performance page for the risk manager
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

  if (error) return <Alert type="error" showIcon title="Could not load the model information" description={error} />;
  if (!info) return <Spin size="large" style={{ display: "block", marginTop: 80 }} />;

  return (
    <>
      <Typography.Title level={3}>Model Performance</Typography.Title>
      <Descriptions size="small" column={4} style={{ marginBottom: 16 }}>
        <Descriptions.Item label="Model in use">{info.best_model_display_name}</Descriptions.Item>
        <Descriptions.Item label="Model version">{info.model_version}</Descriptions.Item>
        <Descriptions.Item label="Training data">
          Months 0-5: {info.data.n_train.toLocaleString("en")} rows, fraud {pct(info.data.train_fraud_rate, 2)}
        </Descriptions.Item>
        <Descriptions.Item label="Test data">
          Months 6-7: {info.data.n_test.toLocaleString("en")} rows, fraud {pct(info.data.test_fraud_rate, 2)}
        </Descriptions.Item>
      </Descriptions>

      <Card title="Comparison of the three models" style={{ marginBottom: 16 }}>
        <ModelComparisonTable models={info.models} bestModel={info.best_model} />
        <Typography.Paragraph type="secondary" style={{ marginTop: 8, marginBottom: 0 }}>
          The model is selected by cross-validation only: {info.selection_rule}. The test set is used once.
        </Typography.Paragraph>
      </Card>

      <Card title="Risk thresholds: recall against false positives" style={{ marginBottom: 16 }}>
        <ThresholdPanel curve={info.threshold_curve} thresholds={info.thresholds} />
      </Card>

      <Row gutter={16}>
        <Col xs={24} lg={14}>
          <Card title="What the model looks at (SHAP importance)">
            <ShapImportanceChart items={info.shap_importance} />
          </Card>
        </Col>
        <Col xs={24} lg={10}>
          <Card title="False positive rate by age group">
            <FairnessChart fairness={info.fairness} />
          </Card>
        </Col>
      </Row>
    </>
  );
}
