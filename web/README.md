# web/ 前端（React + TypeScript + Vite + Ant Design + ECharts）

只有两个页面（计划书 2.2、3.5）：

| 页面 | 地址 | 谁用 | 调用的接口 |
| --- | --- | --- | --- |
| 顾客风险评估 | `/assessment` | 银行柜员（用户故事 1–3） | `GET /sample`、`POST /predict`、`GET /predictions` |
| 模型效果展示 | `/performance` | 风控主管（用户故事 5、6） | `GET /model/info` |

线上开卡系统（用户故事 4）不经过页面，直接调用同一个 `POST /predict`。

```
web/src/
├── main.tsx               入口（中文语言包）
├── App.tsx                布局和路由
├── api/
│   ├── client.ts          调后端的函数（都走 /api 前缀）
│   └── types.ts           和后端对应的类型
├── constants/features.ts  30 个特征的中文说明、柜员 10 项 / 系统 20 项
├── pages/
│   ├── RiskAssessment.tsx     顾客风险评估页
│   └── ModelPerformance.tsx   模型效果展示页
└── components/
    ├── ApplicationForm.tsx        柜员填 10 项 + 系统带入 20 项（只读）+「载入示例顾客」
    ├── RiskResultCard.tsx         风险概率、等级、开卡建议、前 5 个原因
    ├── RecentPredictionsTable.tsx 最近 20 条评估记录，可按日期、风险等级筛选
    ├── ModelComparisonTable.tsx   三模型对比表
    ├── ThresholdPanel.tsx         阈值滑块，召回率和误报率跟着变
    ├── ShapImportanceChart.tsx    SHAP 特征重要性图
    ├── FairnessChart.tsx          年龄组误报率图
    ├── EChart.tsx                 ECharts 小包装
    └── format.ts                  百分比、颜色、开卡建议文字
```

## 运行

```bash
# 本机开发（后端先在 8000 端口跑起来）
cd web && npm install && npm run dev      # http://localhost:5173

# 或者在项目根目录一条命令起前端、后端、PostgreSQL
docker compose up --build                 # http://localhost:8080
```
