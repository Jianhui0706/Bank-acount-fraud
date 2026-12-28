// Recent assessments from the predictions table, filtered by date and risk level
import { useCallback, useEffect, useState } from "react";
import { Card, DatePicker, Select, Space, Table, Tag } from "antd";
import type { Dayjs } from "dayjs";
import { getPredictions } from "../api/client";
import type { PredictionRecord, RiskLevel } from "../api/types";
import { DECISION_TEXT, RISK_COLORS, pct } from "./format";

export default function RecentPredictionsTable({ refreshKey }: { refreshKey: number }) {
  const [rows, setRows] = useState<PredictionRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [riskLevel, setRiskLevel] = useState<RiskLevel | undefined>();
  const [range, setRange] = useState<[Dayjs | null, Dayjs | null] | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    getPredictions({
      limit: 20,
      risk_level: riskLevel,
      date_from: range?.[0]?.format("YYYY-MM-DD"),
      date_to: range?.[1]?.format("YYYY-MM-DD"),
    })
      .then(setRows)
      .finally(() => setLoading(false));
  }, [riskLevel, range]);

  useEffect(load, [load, refreshKey]);

  return (
    <Card
      title="Last 20 assessments"
      style={{ marginTop: 16 }}
      extra={
        <Space>
          <Select
            allowClear
            placeholder="Risk level"
            style={{ width: 110 }}
            value={riskLevel}
            onChange={setRiskLevel}
            options={["Low", "Medium", "High"].map((v) => ({ value: v, label: `${v} risk` }))}
          />
          <DatePicker.RangePicker value={range} onChange={(v) => setRange(v)} />
        </Space>
      }
    >
      <Table<PredictionRecord>
        rowKey="id"
        size="small"
        loading={loading}
        dataSource={rows}
        pagination={false}
        columns={[
          { title: "No.", dataIndex: "id", width: 80 },
          {
            title: "Time",
            dataIndex: "created_at",
            render: (v: string) => new Date(v).toLocaleString("en-AU"),
          },
          { title: "Channel", dataIndex: "channel", width: 100 },
          { title: "Risk score", dataIndex: "fraud_probability", render: (v: number) => pct(v, 2) },
          {
            title: "Risk level",
            dataIndex: "risk_level",
            render: (v: RiskLevel) => <Tag color={RISK_COLORS[v]}>{v}</Tag>,
          },
          { title: "Recommendation", dataIndex: "decision", render: (v: string) => DECISION_TEXT[v] ?? v },
        ]}
      />
    </Card>
  );
}
