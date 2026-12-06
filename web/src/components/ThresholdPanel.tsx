// 阈值滑块（用户故事 5）：拖动阈值，召回率和误报率跟着变。数据是 6–7 月测试集上算好的曲线。
import { useMemo, useState } from "react";
import { Col, Row, Slider, Statistic, Typography } from "antd";
import type { CurvePoint, Thresholds } from "../api/types";
import EChart from "./EChart";
import { num, pct } from "./format";

interface Props {
  curve: CurvePoint[];
  thresholds: Thresholds;
}

function nearestIndex(curve: CurvePoint[], threshold: number) {
  let best = 0;
  curve.forEach((p, i) => {
    if (Math.abs(p.threshold - threshold) < Math.abs(curve[best].threshold - threshold)) best = i;
  });
  return best;
}

export default function ThresholdPanel({ curve, thresholds }: Props) {
  const highIndex = useMemo(() => nearestIndex(curve, thresholds.high), [curve, thresholds]);
  const mediumIndex = useMemo(() => nearestIndex(curve, thresholds.medium), [curve, thresholds]);
  const [index, setIndex] = useState(highIndex);
  const point = curve[index];

  const option = useMemo(
    () => ({
      tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v) },
      legend: { data: ["召回率", "误报率"], top: 0, right: 0 },
      grid: { left: 50, right: 40, top: 40, bottom: 50 },
      xAxis: {
        type: "category",
        name: "阈值",
        data: curve.map((p) => p.threshold.toFixed(3)),
        axisLabel: { interval: Math.ceil(curve.length / 8) },
      },
      yAxis: { type: "value", max: 1, axisLabel: { formatter: (v: number) => `${v * 100}%` } },
      series: [
        {
          name: "召回率",
          type: "line",
          showSymbol: false,
          data: curve.map((p) => p.recall),
          markLine: {
            symbol: "none",
            label: { formatter: "当前阈值" },
            data: [{ xAxis: index }],
          },
        },
        { name: "误报率", type: "line", showSymbol: false, data: curve.map((p) => p.fpr) },
      ],
    }),
    [curve, index],
  );

  return (
    <>
      <Typography.Paragraph type="secondary">
        阈值越低，抓到的欺诈越多，但被冤枉的正常客户也越多。当前高风险线 {num(thresholds.high)}
        （在 0–5 月验证预测上误报率 {pct(thresholds.high_fpr, 0)}），中风险线 {num(thresholds.medium)}
        （误报率 {pct(thresholds.medium_fpr, 0)}）。
      </Typography.Paragraph>
      <Slider
        min={0}
        max={curve.length - 1}
        value={index}
        onChange={setIndex}
        tooltip={{ formatter: (i) => (i === undefined ? "" : `阈值 ${num(curve[i].threshold)}`) }}
        marks={{ [mediumIndex]: "中", [highIndex]: "高" }}
      />
      <Row gutter={16} style={{ marginBottom: 16 }}>
        <Col span={6}>
          <Statistic title="阈值" value={num(point.threshold)} />
        </Col>
        <Col span={6}>
          <Statistic title="召回率（抓到的欺诈）" value={pct(point.recall)} />
        </Col>
        <Col span={6}>
          <Statistic title="误报率（被冤枉的正常客户）" value={pct(point.fpr, 2)} />
        </Col>
        <Col span={6}>
          <Statistic title="被拦下的申请占比" value={pct(point.flagged_share, 2)} />
        </Col>
      </Row>
      <EChart option={option} height={300} />
    </>
  );
}
