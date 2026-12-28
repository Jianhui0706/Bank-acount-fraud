# Bank Account Opening Fraud Detection

Data analysis and machine learning on the Kaggle Bank Account Fraud (BAF) dataset: exploring the data, preprocessing, three models (Logistic Regression, Random Forest, XGBoost), a FastAPI backend, MySQL and a React frontend. Everything runs on one computer.

- Task: give every account opening application a fraud risk score, a risk level (Low / Medium / High), a recommendation and the top 5 risk reasons
- Data: `Base.csv`, 1,000,000 applications, 1.10% fraud, 8 months (month 0-7)
- Main metric: Recall@5%FPR (how much fraud is caught while wrongly blocking at most 5% of genuine customers); PR-AUC as second metric
- Validation: 4-fold walk-forward cross-validation on months 0-5; months 6-7 are the final test, used once

## Notebooks

Start with 01, the main analysis of the data.

| Notebook | Section of the project design | Content |
|---|---|---|
| `01_data_exploration.ipynb` | 3.1 Exploratory data analysis | Summary statistics, distributions, outliers, missing and negative values, how fraud differs, new features, changes over time, Base against the 5 Variants, cross-validation design |
| `02_data_preprocessing.ipynb` | 3.2 Data preprocessing | Splitting missing values, new features, encoding, standardisation, star schema |
| `03_model_training.ipynb` | 3.3 Three models | How the models work and why they were chosen, fair comparison, tuning (reads months 0-5 from MySQL) |
| `04_model_evaluation_dashboard.ipynb` | 3.4 Model evaluation | Metrics, thresholds, SHAP, fairness, 5 other datasets, net benefit; metrics written back to MySQL |

## Folder structure

```
├── pyproject.toml          dependencies
├── data/                   raw data (not in Git, see data/README.md)
├── notebooks/              the 4 notebooks above
├── models/                 trained model and model_info.json (not in Git)
├── optuna.db               tuning history; with it notebook 03 takes minutes instead of hours (not in Git)
├── reports/                figures and tables, created when training runs from the command line
├── docker-compose.yml      starts MySQL, the backend and the frontend
├── src/fraud_detection/    modelling code, shared by training and the backend
│   ├── config.py           paths, month split, random seed, 5% false positive rate
│   ├── plotting.py         chart style of the notebooks
│   ├── data/               schema.py (groups of the 30 features), loader.py (reads Base / Variants)
│   ├── database/           MySQL star schema: SQL, loading, queries, model metrics
│   ├── preprocessing/      missing.py, cleaning.py, features.py, pipeline.py
│   ├── validation/         splits.py (walk-forward), metrics.py (Recall@5%FPR, PR-AUC)
│   ├── model/              one file per model
│   ├── training/           cross-validation, Optuna tuning, final training
│   ├── evaluation/         thresholds, SHAP, fairness, Variant test, net benefit
│   └── inference/          load the model, one application -> risk result
├── api/                    backend: FastAPI + MySQL
├── web/                    frontend: React + TypeScript + Ant Design + ECharts
└── tests/                  unit tests, same structure as src
```

## Run it

```bash
# 1. Install the dependencies (Python 3.11 or later)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Prepare the data: put archive.zip from Kaggle in data/, then
python -m fraud_detection.data.loader --all

# 3. Open the notebooks. 01 only needs the data from step 2
jupyter lab notebooks/

# 4. For 02 to 04: start MySQL and load the star schema (1 fact table + 6 dimension tables)
docker compose up -d db
python -m fraud_detection.database.load

# 5. Run the tests (small fake samples, no real data needed)
pytest
```

To look at the database in MySQL Workbench: host `127.0.0.1`, port `3306`, user and password `fraud`, database `bank_fraud`.

## Training from the command line

The notebooks use the same code, so this is only needed to train without opening them.

```bash
# 4-fold walk-forward cross-validation (logged to MLflow)
python -m fraud_detection.training.cross_validate --model all                   # baseline of the three models
python -m fraud_detection.training.cross_validate --model logistic_regression --pca 5   # with and without PCA
python -m fraud_detection.training.cross_validate --model xgboost --feature-ablation    # do the new features help?

# Tune hyperparameters with Optuna; the result goes to models/best_params.json
python -m fraud_detection.training.tune --model all --n-trials 20

# Retrain on months 0-5, set the thresholds, test once on months 6-7, SHAP, fairness, save to models/
python -m fraud_detection.training.train_final

# Test on months 6-7 of Variant I-V
python -m fraud_detection.evaluation.variants

# View all experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

For a quick trial add `--sample-frac 0.1` to cross_validate, tune or train_final (10% of each month). Do not use it for final results.

## Frontend, backend and database

```bash
docker compose up --build
# Frontend http://localhost:8080 (risk assessment, model performance)
# API documentation http://localhost:8000/docs, MySQL on port 3306
```

`models/` must contain `model.joblib` (created by notebook 04 or by training); the backend only loads it. See [api/README.md](api/README.md) for the endpoints and [web/README.md](web/README.md) for the pages.

## Preprocessing

| Step | Code | What it does |
|---|---|---|
| Split missing values | `preprocessing/missing.py` | 6 features use negative numbers for missing values; each becomes the real value (NaN if missing) and a 0 / 1 "is missing" feature |
| Clean | `preprocessing/cleaning.py` | keep negative credit_risk_score; cap velocity_6h at 0; drop device_fraud_count |
| New features | `preprocessing/features.py` | velocity_ratio, limit_income_ratio, addr_total_months, phone_valid_count, email_risk, dob_email_bin |
| Encode per model | `preprocessing/pipeline.py` | Logistic Regression: median placeholder + standardisation + one-hot; Random Forest and XGBoost: NaN read directly + ordinal encoding |

The age group (<50 / ≥50) is never a feature, only used for the fairness check. month is only used to split the data.
