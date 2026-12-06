// 最近的评估记录（用户故事 3）：数据来自数据库的 predictions 表，可按日期和风险等级筛选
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
      title="最近 20 条评估记录"
      style={{ marginTop: 16 }}
      extra={
        <Space>
          <Select
            allowClear
            placeholder="风险等级"
            style={{ width: 110 }}
            value={riskLevel}
            onChange={setRiskLevel}
            options={["低", "中", "高"].map((v) => ({ value: v, label: `${v}风险` }))}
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
          { title: "编号", dataIndex: "id", width: 80 },
          {
            title: "评估时间",
            dataIndex: "created_at",
            render: (v: string) => new Date(v).toLocaleString("zh-CN"),
          },
          { title: "渠道", dataIndex: "channel", width: 80 },
          { title: "风险概率", dataIndex: "fraud_probability", render: (v: number) => pct(v, 2) },
          {
            title: "风险等级",
            dataIndex: "risk_level",
            render: (v: RiskLevel) => <Tag color={RISK_COLORS[v]}>{v}</Tag>,
          },
          { title: "开卡建议", dataIndex: "decision", render: (v: string) => DECISION_TEXT[v] ?? v },
        ]}
      />
    </Card>
  );
}
