# 银行开户欺诈检测

基于 Kaggle Bank Account Fraud（BAF）数据集的端到端机器学习项目：从数据观察、预处理、三种模型（逻辑回归、随机森林、XGBoost）到 FastAPI 后端、MySQL 和 React 前端，全部先在本机跑通。

- 任务：为每一条开户申请输出欺诈风险概率，给出风险等级（低 / 中 / 高）、开卡建议和前 5 个风险原因
- 数据：`Base.csv`，100 万条申请，欺诈占 1.10%，8 个月（month 0–7）
- 主指标：Recall@5%FPR（误报率不超过 5% 时能抓到多少欺诈），参考 PR-AUC
- 验证：0–5 月做 4 折 walk-forward 交叉验证，6–7 月留作最终测试，只评估一次

## 目录结构

```
├── pyproject.toml          依赖，一条命令装好
├── data/                   原始数据（不进 Git，见 data/README.md）
├── notebooks/              4 个 Notebook：01 数据观察、02 数据预处理、03 模型训练、04 模型评估与看板
├── models/                 训练好的模型和 model_info.json（不进 Git）
├── reports/                训练生成的图和对比表（SHAP 重要性图、三模型对比表、Variant 结果）
├── src/fraud_detection/    建模代码，训练和后端预测共用同一份
│   ├── config.py           路径、月份划分、随机种子、5% 误报率
│   ├── data/               schema.py（30 个特征分组）、loader.py（读 Base / Variant）
│   ├── database/           MySQL 星型模型：建表 SQL、载入、取数、写回模型指标
│   ├── preprocessing/      missing.py、cleaning.py、features.py、pipeline.py
│   ├── validation/         splits.py（walk-forward）、metrics.py（Recall@5%FPR、PR-AUC）
│   ├── model/              每个模型一个文件
│   ├── training/           交叉验证、Optuna 调参、最终训练
│   ├── evaluation/         阈值、SHAP、公平性、Variant 测试、净收益
│   └── inference/          加载模型，一条申请 → 风险结果
├── api/                    后端 FastAPI + MySQL
├── web/                    前端 React + TypeScript + Ant Design + ECharts
└── tests/                  单元测试，和 src 一一对应
```

## 本机运行

```bash
# 1. 装依赖（Python 3.11 及以上）
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. 准备数据：把 Kaggle 下载的 archive.zip 放到 data/，然后
python -m fraud_detection.data.loader

# 3. 启动 MySQL，把数据清洗、整理后载入星型模型（1 张事实表 + 6 张维度表）
docker compose up -d db
python -m fraud_detection.database.load

# 4. 跑测试（用按真实结构造的小样本，不需要真实数据）
pytest
```

用 MySQL Workbench 查看：主机 `127.0.0.1`，端口 `3306`，用户和密码都是 `fraud`，数据库 `bank_fraud`。

## Notebook

`jupyter lab` 打开 `notebooks/`，按 01 → 04 的顺序运行。01 看原始数据；02 讲清洗、整理和编码；03 从 MySQL 读 0–5 月的数据，做交叉验证和调参；04 在 6–7 月和另外 5 个数据集上评估，画图，并把指标写回 MySQL。

下面「训练流程」里的命令和 Notebook 用的是同一份代码，不想开 Notebook 时可以直接用命令行跑。

## 训练流程（在真实数据上，本机运行）

```bash
# 工单 09、11–13：4 折 walk-forward 交叉验证（结果记录到 MLflow）
python -m fraud_detection.training.cross_validate --model all                   # 三个模型的基线
python -m fraud_detection.training.cross_validate --model logistic_regression --pca 5   # 加 / 不加 PCA
python -m fraud_detection.training.cross_validate --model xgboost --feature-ablation    # 新特征有没有提升

# 工单 14：Optuna 调超参数，每组超参数的得分 = 4 折平均 Recall@5%FPR，结果写进 models/best_params.json
python -m fraud_detection.training.tune --model all --n-trials 20

# 工单 15–18：0–5 月重训、定阈值、6–7 月只测一次、SHAP、公平性，保存到 models/
python -m fraud_detection.training.train_final

# 工单 29：在 Variant I–V 的 6–7 月上测试（先 python -m fraud_detection.data.loader --all）
python -m fraud_detection.evaluation.variants

# 查看所有实验记录
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

想先快速走通，可以给 cross_validate、tune、train_final 加 `--sample-frac 0.1`（每个月只取 10%），正式结果不要加。

## 前端、后端和数据库

```bash
docker compose up --build
# 前端 http://localhost:8080（顾客风险评估、模型效果展示）
# 后端接口文档 http://localhost:8000/docs，MySQL 在 3306
```

要先在本机训练好模型（`models/` 里有 `model.joblib`），后端启动时只加载、不训练。接口和测试见 [api/README.md](api/README.md)，页面见 [web/README.md](web/README.md)。

## 预处理一览（计划书 3.2）

| 步骤 | 代码 | 做什么 |
| --- | --- | --- |
| 缺失值拆分 | `preprocessing/missing.py` | 6 个用负数表示缺失的特征，各拆成「真实数值（没填为 NaN）」和 0 / 1「是否缺失」 |
| 清洗 | `preprocessing/cleaning.py` | credit_risk_score 负值保留；velocity_6h 截断到 0；删 device_fraud_count |
| 新特征 | `preprocessing/features.py` | velocity_ratio、limit_income_ratio、addr_total_months、phone_valid_count、email_risk、dob_email_bin |
| 按模型编码 | `preprocessing/pipeline.py` | 逻辑回归：中位数占位 + 标准化 + 独热编码；随机森林和 XGBoost：直接读 NaN + 序号编码 |

age_group（<50 / ≥50）不进模型，只在公平性检查时分组用；month 只用来划分训练和验证，不作为特征。

## 进度

按 Jira Sprint 1 的工单顺序推进，详见计划书第四部分。
