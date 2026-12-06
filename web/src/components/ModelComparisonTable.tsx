// 三种模型的对比表（用户故事 5）：交叉验证（0–5 月，选模型用）和测试集（6–7 月，只评估一次）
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
          title: "模型",
          dataIndex: "display_name",
          render: (name: string, m) => (
            <>
              {name} {m.name === bestModel && <Tag color="blue">最优</Tag>}
            </>
          ),
        },
        {
          title: "交叉验证（0–5 月，4 折平均）",
          children: [
            { title: "Recall@5%FPR", render: (_, m) => pct(m.cv.recall_at_5fpr) },
            { title: "PR-AUC", render: (_, m) => pct(m.cv.pr_auc) },
          ],
        },
        {
          title: "测试集（6–7 月）",
          children: [
            { title: "Recall@5%FPR", render: (_, m) => pct(m.test.recall_at_5fpr) },
            { title: "PR-AUC", render: (_, m) => pct(m.test.pr_auc) },
            { title: "高风险线召回率", render: (_, m) => pct(m.test.recall_at_high_threshold) },
            { title: "高风险线误报率", render: (_, m) => pct(m.test.fpr_at_high_threshold) },
          ],
        },
      ]}
    />
  );
}
