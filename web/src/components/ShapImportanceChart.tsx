// SHAP feature importance: what the model mainly looks at
import { useMemo } from "react";
import type { ModelInfo } from "../api/types";
import EChart from "./EChart";

export default function ShapImportanceChart({ items }: { items: ModelInfo["shap_importance"] }) {
  const top = items.slice(0, 15).reverse();
  const option = useMemo(
    () => ({
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 230, right: 30, top: 10, bottom: 30 },
      xAxis: { type: "value", name: "Mean |SHAP value|" },
      yAxis: { type: "category", data: top.map((d) => d.label) },
      series: [
        {
          type: "bar",
          data: top.map((d) => Number(d.mean_abs_shap.toFixed(4))),
          itemStyle: { color: "#4C78A8" },
        },
      ],
    }),
    [top],
  );
  return <EChart option={option} height={Math.max(300, top.length * 26)} />;
}
