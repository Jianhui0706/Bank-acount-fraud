# web/ frontend (React + TypeScript + Vite + Ant Design + ECharts)

| Page | Address | User | Endpoints |
| --- | --- | --- | --- |
| Risk Assessment | `/assessment` | bank teller | `GET /sample`, `POST /predict`, `GET /predictions` |
| Model Performance | `/performance` | risk manager | `GET /model/info` |

The online account-opening system calls the same `POST /predict` directly, without a page.

```
web/src/
├── main.tsx               entry point
├── App.tsx                layout and routes
├── api/
│   ├── client.ts          functions that call the backend (all under /api)
│   └── types.ts           types matching the backend
├── constants/features.ts  labels of the 30 features, 10 teller items / 20 system items
├── pages/
│   ├── RiskAssessment.tsx     risk assessment page
│   └── ModelPerformance.tsx   model performance page
└── components/
    ├── ApplicationForm.tsx        10 teller items + 20 system items (read-only) + "Load sample customer"
    ├── RiskResultCard.tsx         risk score, risk level, recommendation, top 5 reasons
    ├── RecentPredictionsTable.tsx last 20 assessments, filtered by date and risk level
    ├── ModelComparisonTable.tsx   comparison of the three models
    ├── ThresholdPanel.tsx         threshold slider with recall and false positive rate
    ├── ShapImportanceChart.tsx    SHAP feature importance
    ├── FairnessChart.tsx          false positive rate by age group
    ├── EChart.tsx                 small ECharts wrapper
    └── format.ts                  percentages, colours, recommendation text
```

## Run

```bash
# Development (start the backend on port 8000 first)
cd web && npm install && npm run dev      # http://localhost:5173

# Or everything with one command in the project root
docker compose up --build                 # http://localhost:8080
```
