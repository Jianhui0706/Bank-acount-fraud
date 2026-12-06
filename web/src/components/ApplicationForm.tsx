// 顾客信息录入（2.2）：柜员填 10 项，其余 20 项由系统带入并只读显示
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
  if (BINARY_FEATURES.has(feature)) return value === 1 ? "是" : "否";
  if (typeof value === "number" && NEGATIVE_AS_MISSING.has(feature) && value < 0) return "缺失";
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
      // 选填的三项在数据里用 -1 表示「没填」，表单上显示为空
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
    <Select options={options.map((o) => ({ value: o, label: String(o) }))} placeholder="请选择" />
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
        placeholder={optional ? "顾客答不上来可以留空" : undefined}
      />
    );
  };

  return (
    <Card
      title="顾客信息"
      extra={
        <Button icon={<CloudDownloadOutlined />} loading={loadingSample} onClick={loadSample}>
          载入示例顾客
        </Button>
      }
    >
      <Form form={form} layout="vertical" onFinish={submit}>
        <Typography.Title level={5}>柜员填写（10 项）</Typography.Title>
        <Row gutter={16}>
          {TELLER_FEATURES.map((f) => (
            <Col xs={24} sm={12} lg={8} xl={6} key={f}>
              <Form.Item
                name={f}
                label={FEATURE_LABELS[f]}
                tooltip={f}
                rules={TELLER_OPTIONAL_FEATURES.includes(f) ? [] : [{ required: true, message: "请填写" }]}
              >
                {tellerInput(f)}
              </Form.Item>
            </Col>
          ))}
        </Row>

        <Typography.Title level={5}>系统自动带入（20 项，只读）</Typography.Title>
        {systemValues ? (
          <Descriptions size="small" bordered column={{ xs: 1, sm: 2, lg: 3, xl: 4 }}>
            {SYSTEM_FEATURES.map((f) => (
              <Descriptions.Item key={f} label={FEATURE_LABELS[f]}>
                {displaySystemValue(f, systemValues[f])}
              </Descriptions.Item>
            ))}
          </Descriptions>
        ) : (
          <Empty description="这些信息来自银行内部系统。演示时点右上角「载入示例顾客」，从 6–7 月测试数据里带入一条真实申请" />
        )}

        <Space style={{ marginTop: 16 }}>
          <Button type="primary" htmlType="submit" icon={<SendOutlined />} loading={submitting} disabled={!systemValues}>
            提交评估
          </Button>
        </Space>
      </Form>
    </Card>
  );
}
