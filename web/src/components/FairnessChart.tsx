// 年龄组误报率对比图（用户故事 6）：模型公不公平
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
      xAxis: { type: "category", data: fairness.groups.map((g) => `${g.group} 岁`) },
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
        用高风险线（阈值 {num(fairness.threshold)}）在 6–7 月测试集上算。两组误报率之比{" "}
        {num(fairness.fpr_ratio, 3)}（{fairness.ratio_definition}）。年龄组只在评估时用，不作为特征。
      </Typography.Paragraph>
    </>
  );
}
