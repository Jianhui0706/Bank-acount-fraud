// Customer details: 10 items from the teller, 20 filled in by the system and shown read-only
import { useState } from "react";
import { Button, Card, Col, Descriptions, Empty, Form, InputNumber, Row, Select, Space, Typography } from "antd";
import { CloudDownloadOutlined, SendOutlined } from "@ant-design/icons";
import type { ApplicationFeatures } from "../api/types";
import {
  AGE_OPTIONS,
  BINARY_FEATURES,
  CATEGORY_OPTIONS,
  FEATURE_LABELS,
  INCOME_OPTIONS,
  NEGATIVE_AS_MISSING,
  SYSTEM_FEATURES,
  TELLER_FEATURES,
  TELLER_OPTIONAL_FEATURES,
} from "../constants/features";

interface Props {
  loadingSample: boolean;
  submitting: boolean;
  onLoadSample: () => Promise<ApplicationFeatures | null>;
  onSubmit: (features: ApplicationFeatures) => void;
}

function displaySystemValue(feature: string, value: number | string | null | undefined) {
  if (value === null || value === undefined) return "—";
  if (BINARY_FEATURES.has(feature)) return value === 1 ? "Yes" : "No";
  if (typeof value === "number" && NEGATIVE_AS_MISSING.has(feature) && value < 0) return "Missing";
  if (typeof value === "number" && !Number.isInteger(value)) return value.toFixed(3);
  return String(value);
}

export default function ApplicationForm({ loadingSample, submitting, onLoadSample, onSubmit }: Props) {
  const [form] = Form.useForm();
  const [systemValues, setSystemValues] = useState<ApplicationFeatures | null>(null);

  const loadSample = async () => {
    const sample = await onLoadSample();
    if (!sample) return;
    const teller: Record<string, unknown> = {};
    TELLER_FEATURES.forEach((f) => {
      const v = sample[f];
      // The four optional items use negatives for "not provided" in the data; show them as blank
      teller[f] = TELLER_OPTIONAL_FEATURES.includes(f) && typeof v === "number" && v < 0 ? null : v;
    });
    form.setFieldsValue(teller);
    setSystemValues(Object.fromEntries(SYSTEM_FEATURES.map((f) => [f, sample[f]])));
  };

  const submit = (teller: ApplicationFeatures) => {
    if (!systemValues) return;
    const features: ApplicationFeatures = { ...systemValues };
    TELLER_FEATURES.forEach((f) => {
      features[f] = teller[f] ?? null;
    });
    onSubmit(features);
  };

  const select = (options: (string | number)[]) => (
    <Select options={options.map((o) => ({ value: o, label: String(o) }))} placeholder="Select" />
  );

  const tellerInput = (feature: string) => {
    if (feature === "income") return select(INCOME_OPTIONS);
    if (feature === "customer_age") return select(AGE_OPTIONS);
    if (feature in CATEGORY_OPTIONS) return select(CATEGORY_OPTIONS[feature]);
    const optional = TELLER_OPTIONAL_FEATURES.includes(feature);
    return (
      <InputNumber
        style={{ width: "100%" }}
        min={optional ? 0 : undefined}
        precision={feature === "intended_balcon_amount" ? 2 : undefined}
        placeholder={optional ? "Leave blank if unknown" : undefined}
      />
    );
  };

  return (
    <Card
      title="Customer details"
      extra={
        <Button icon={<CloudDownloadOutlined />} loading={loadingSample} onClick={loadSample}>
          Load sample customer
        </Button>
      }
    >
      <Form form={form} layout="vertical" onFinish={submit}>
        <Typography.Title level={5}>Filled in by the teller (10 items)</Typography.Title>
        <Row gutter={16}>
          {TELLER_FEATURES.map((f) => (
            <Col xs={24} sm={12} lg={8} xl={6} key={f}>
              <Form.Item
                name={f}
                label={FEATURE_LABELS[f]}
                tooltip={f}
                rules={TELLER_OPTIONAL_FEATURES.includes(f) ? [] : [{ required: true, message: "Required" }]}
              >
                {tellerInput(f)}
              </Form.Item>
            </Col>
          ))}
        </Row>

        <Typography.Title level={5}>Filled in by the system (20 items, read-only)</Typography.Title>
        {systemValues ? (
          <Descriptions size="small" bordered column={{ xs: 1, sm: 2, lg: 3, xl: 4 }}>
            {SYSTEM_FEATURES.map((f) => (
              <Descriptions.Item key={f} label={FEATURE_LABELS[f]}>
                {displaySystemValue(f, systemValues[f])}
              </Descriptions.Item>
            ))}
          </Descriptions>
        ) : (
          <Empty description={'These items come from internal bank systems. For a demo, click "Load sample customer" to load a real application from the test months 6-7'} />
        )}

        <Space style={{ marginTop: 16 }}>
          <Button type="primary" htmlType="submit" icon={<SendOutlined />} loading={submitting} disabled={!systemValues}>
            Assess risk
          </Button>
        </Space>
      </Form>
    </Card>
  );
}
