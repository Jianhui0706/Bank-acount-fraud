# Bank Account Opening Fraud Detection

Data analysis and machine learning on the Kaggle Bank Account Fraud (BAF) dataset: exploring the data, preprocessing, three models (Logistic Regression, Random Forest, XGBoost), a FastAPI backend, MySQL and a React frontend. Everything runs on one computer.

- Task: give every account opening application a fraud risk score, a risk level (Low / Medium / High), a recommendation and the top 5 risk reasons
- Data: `Base.csv`, 1,000,000 applications, 1.10% fraud, 8 months (month 0-7)
- Main metric: Recall@5%FPR (share of fraud detected at a false positive rate of at most 5%); PR-AUC as second metric
- Validation: 4-fold walk-forward cross-validation on months 0-5; months 6-7 are the final test, used once

**Project report**: [Project Proposal (PDF, 14 pages)](docs/project-proposal.pdf) with the business background, system design, main findings and model results. The single page with an AI chat box and the cloud deployment described there are planned and not built yet.

## Notebooks

Notebook 01 contains the main data analysis.

| Notebook | Topic | Content |
|---|---|---|
| `01_data_exploration.ipynb` | Exploratory data analysis | Summary statistics, distributions, outliers, missing and negative values, fraud patterns, new features, monthly changes, comparison with the 5 Variants, cross-validation design |
| `02_data_preprocessing.ipynb` | Data preprocessing | Splitting missing values, new features, encoding, standardisation, star schema |
| `03_model_training.ipynb` | Model training | Models, comparison setup, experiments, tuning (reads months 0-5 from MySQL) |
| `04_model_evaluation_dashboard.ipynb` | Model evaluation | Metrics, thresholds, SHAP, fairness, 5 other datasets, net benefit; metrics written back to MySQL |

## Folder structure

```
├── requirements.txt        everything to install, with pip install -r requirements.txt
├── pyproject.toml          settings of the fraud_detection package, used by the Docker image
├── data/                   raw data (not in Git, see data/README.md)
├── docs/                   project report (PDF)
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

Requirements: Python 3.12 or 3.13 and [Docker Desktop](https://docs.docker.com/desktop/setup/install/mac-install/), which runs MySQL. MySQL itself does not have to be installed. Run all commands in the project folder.

### First time

```bash
# 1. Create an environment and install everything: packages, Jupyter and the code of this project
conda create -n fraud python=3.13 -y && conda activate fraud
#    without Anaconda: python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Prepare the data (skip this if data/base.parquet already exists): put archive.zip from Kaggle in data/, then
python -m fraud_detection.data.loader --all

# 3. Open Docker Desktop, start MySQL and load the data (1 fact table + 6 dimension tables)
docker compose up -d --wait db
python -m fraud_detection.database.load

# 4. Open the notebooks and choose Run > Run All Cells
jupyter lab
```

A `.env` file is not needed: the default user, password and database are the same in `docker-compose.yml` and in the code.

### Every time after that

```bash
# Open Docker Desktop first
conda activate fraud
docker compose up -d --wait db     # the data is still there, no need to load it again
jupyter lab
```

Notebook 01 only reads the files in `data/` and does not need Docker. `docker compose stop db` stops MySQL and keeps the data; `docker compose down -v` deletes the data.

### Check the database

```bash
docker compose exec db mysql -ufraud -pfraud bank_fraud -e "SELECT COUNT(*) AS applications, SUM(fraud_bool) AS fraud FROM fact_application"
# expected: 1000000 applications, 11029 fraud
```

MySQL Workbench: host `127.0.0.1`, port `3306`, user and password `fraud`, database `bank_fraud`.

### If something goes wrong

| Message | Solution |
|---|---|
| `Cannot connect to the Docker daemon` | Open Docker Desktop and wait until it is running |
| `Can't connect to MySQL server` | Run `docker compose up -d --wait db` |
| Port 3306 `already in use` or `already allocated` | Another MySQL is running on this computer; stop it first |
| `fact_application already has data` | The data is already loaded; to load it again add `--replace` |
| XGBoost: `libomp` not found (Mac) | Run `brew install libomp` once |

### Tests

```bash
pytest     # small fake samples, no real data needed
```

## Training from the command line

The notebooks use the same code, so this is only needed to train without opening them.

```bash
# 4-fold walk-forward cross-validation (logged to MLflow)
python -m fraud_detection.training.cross_validate --model all                   # baseline of the three models
python -m fraud_detection.training.cross_validate --model logistic_regression --pca 5   # with and without PCA
python -m fraud_detection.training.cross_validate --model xgboost --feature-ablation    # effect of the new features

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
