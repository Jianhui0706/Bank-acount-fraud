// False positive rate by age group: is the model fair?
import { useMemo } from "react";
import { Typography } from "antd";
import type { ModelInfo } from "../api/types";
import EChart from "./EChart";
import { num, pct } from "./format";

export default function FairnessChart({ fairness }: { fairness: ModelInfo["fairness"] }) {
  const option = useMemo(
    () => ({
      tooltip: { valueFormatter: (v: number) => pct(v, 2) },
      grid: { left: 60, right: 20, top: 20, bottom: 30 },
      xAxis: { type: "category", data: fairness.groups.map((g) => `Age ${g.group}`) },
      yAxis: { type: "value", axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(1)}%` } },
      series: [
        {
          type: "bar",
          barWidth: 60,
          data: fairness.groups.map((g) => g.fpr),
          itemStyle: { color: "#F58518" },
          label: { show: true, position: "top", formatter: (p: { value: number }) => pct(p.value, 2) },
        },
      ],
    }),
    [fairness],
  );
  return (
    <>
      <EChart option={option} height={260} />
      <Typography.Paragraph type="secondary">
        Measured on the test months 6-7 at the high-risk line (threshold {num(fairness.threshold)}). Ratio of the two rates:{" "}
        {num(fairness.fpr_ratio, 3)} ({fairness.ratio_definition}). Age groups are only used for this check, never as a feature.
      </Typography.Paragraph>
    </>
  );
}
