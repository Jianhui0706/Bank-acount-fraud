// 评估结果（用户故事 1、2）：风险概率、风险等级、开卡建议、前 5 个风险原因
import { Card, Col, Flex, Row, Statistic, Tag, Typography } from "antd";
import { ArrowDownOutlined, ArrowUpOutlined } from "@ant-design/icons";
import type { PredictResponse } from "../api/types";
import { DECISION_TEXT, RISK_COLORS, pct } from "./format";

export default function RiskResultCard({ result }: { result: PredictResponse }) {
  return (
    <Card title={`评估结果 #${result.id}`} style={{ marginTop: 16 }}>
      <Row gutter={16}>
        <Col xs={24} md={8}>
          <Statistic title="风险概率" value={pct(result.fraud_probability, 2)} />
        </Col>
        <Col xs={24} md={8}>
          <Typography.Text type="secondary">风险等级</Typography.Text>
          <div style={{ marginTop: 8 }}>
            <Tag color={RISK_COLORS[result.risk_level]} style={{ fontSize: 18, padding: "4px 16px" }}>
              {result.risk_level}风险
            </Tag>
          </div>
        </Col>
        <Col xs={24} md={8}>
          <Statistic title="开卡建议" value={DECISION_TEXT[result.decision] ?? result.decision} />
        </Col>
      </Row>

      <Typography.Title level={5} style={{ marginTop: 24 }}>
        前 5 个风险原因（建议重点核实）
      </Typography.Title>
      {result.top_reasons.map((r, i) => (
        <Flex
          key={r.feature}
          justify="space-between"
          align="center"
          style={{ padding: "8px 0", borderBottom: "1px solid #f0f0f0" }}
        >
          <span>
            {i + 1}. {r.label}
            <Typography.Text type="secondary">（{r.feature}）</Typography.Text>：
            <b>{r.value === null ? "—" : String(r.value)}</b>
          </span>
          <Tag color={r.shap > 0 ? "red" : "green"} icon={r.shap > 0 ? <ArrowUpOutlined /> : <ArrowDownOutlined />}>
            {r.direction}
          </Tag>
        </Flex>
      ))}
    </Card>
  );
}
