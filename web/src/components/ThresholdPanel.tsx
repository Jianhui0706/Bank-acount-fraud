// Threshold slider: recall and FPR follow the threshold. Data: a curve computed on months 6-7.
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
      legend: { data: ["Recall", "False positive rate"], top: 0, right: 0 },
      grid: { left: 50, right: 40, top: 40, bottom: 50 },
      xAxis: {
        type: "category",
        name: "Threshold",
        data: curve.map((p) => p.threshold.toFixed(3)),
        axisLabel: { interval: Math.ceil(curve.length / 8) },
      },
      yAxis: { type: "value", max: 1, axisLabel: { formatter: (v: number) => `${v * 100}%` } },
      series: [
        {
          name: "Recall",
          type: "line",
          showSymbol: false,
          data: curve.map((p) => p.recall),
          markLine: {
            symbol: "none",
            label: { formatter: "Current threshold" },
            data: [{ xAxis: index }],
          },
        },
        { name: "False positive rate", type: "line", showSymbol: false, data: curve.map((p) => p.fpr) },
      ],
    }),
    [curve, index],
  );

  return (
    <>
      <Typography.Paragraph type="secondary">
        A lower threshold catches more fraud but wrongly blocks more genuine customers. High-risk line: {num(thresholds.high)}{" "}
        (false positive rate {pct(thresholds.high_fpr, 0)} on the validation months 2-5). Medium-risk line: {num(thresholds.medium)}{" "}
        (false positive rate {pct(thresholds.medium_fpr, 0)}).
      </Typography.Paragraph>
      <Slider
        min={0}
        max={curve.length - 1}
        value={index}
        onChange={setIndex}
        tooltip={{ formatter: (i) => (i === undefined ? "" : `Threshold ${num(curve[i].threshold)}`) }}
        marks={{ [mediumIndex]: "Medium", [highIndex]: "High" }}
      />
      <Row gutter={16} style={{ marginBottom: 16 }}>
        <Col span={6}>
          <Statistic title="Threshold" value={num(point.threshold)} />
        </Col>
        <Col span={6}>
          <Statistic title="Recall (fraud caught)" value={pct(point.recall)} />
        </Col>
        <Col span={6}>
          <Statistic title="FPR (genuine customers blocked)" value={pct(point.fpr, 2)} />
        </Col>
        <Col span={6}>
          <Statistic title="Applications flagged" value={pct(point.flagged_share, 2)} />
        </Col>
      </Row>
      <EChart option={option} height={300} />
    </>
  );
}
