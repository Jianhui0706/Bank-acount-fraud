// Three models side by side: cross-validation (months 0-5, selects the model) and test (months 6-7, once)
import { Table, Tag } from "antd";
import type { ModelResult } from "../api/types";
import { pct } from "./format";

interface Props {
  models: ModelResult[];
  bestModel: string;
}

export default function ModelComparisonTable({ models, bestModel }: Props) {
  return (
    <Table<ModelResult>
      rowKey="name"
      pagination={false}
      size="middle"
      dataSource={models}
      columns={[
        {
          title: "Model",
          dataIndex: "display_name",
          render: (name: string, m) => (
            <>
              {name} {m.name === bestModel && <Tag color="blue">Selected</Tag>}
            </>
          ),
        },
        {
          title: "Cross-validation (months 0-5, 4-fold mean)",
          children: [
            { title: "Recall@5%FPR", render: (_, m) => pct(m.cv.recall_at_5fpr) },
            { title: "PR-AUC", render: (_, m) => pct(m.cv.pr_auc) },
          ],
        },
        {
          title: "Test (months 6-7)",
          children: [
            { title: "Recall@5%FPR", render: (_, m) => pct(m.test.recall_at_5fpr) },
            { title: "PR-AUC", render: (_, m) => pct(m.test.pr_auc) },
            { title: "Recall at high-risk line", render: (_, m) => pct(m.test.recall_at_high_threshold) },
            { title: "FPR at high-risk line", render: (_, m) => pct(m.test.fpr_at_high_threshold) },
          ],
        },
      ]}
    />
  );
}
