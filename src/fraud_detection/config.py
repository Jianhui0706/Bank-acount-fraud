"""Settings shared by the whole project: paths, month split, random seed, scoring rule.

Paths point to data/ and models/ in the repository root by default. Environment variables
can override them (this is how the backend is configured in Docker).
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------- Paths ----------
PROJECT_ROOT = Path(os.getenv("FRAUD_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.getenv("FRAUD_DATA_DIR", PROJECT_ROOT / "data"))
MODEL_DIR = Path(os.getenv("FRAUD_MODEL_DIR", PROJECT_ROOT / "models"))
FIGURE_DIR = Path(os.getenv("FRAUD_FIGURE_DIR", PROJECT_ROOT / "reports" / "figures"))

# ---------- Database ----------
# MySQL (docker compose up -d db). The default matches docker-compose.yml
DATABASE_URL = os.getenv("DATABASE_URL", "mysql://fraud:fraud@127.0.0.1:3306/bank_fraud")

# File names in models/ (written by train_final.py, read by inference/predictor.py and the backend)
MODEL_FILE = "model.joblib"  # preprocessing pipeline + model
INFO_FILE = "model_info.json"  # version, thresholds, metrics, SHAP importance, fairness
SAMPLE_FILE = "sample_applications.parquet"  # test applications (months 6-7) for /sample
BACKGROUND_FILE = "shap_background.parquet"  # SHAP background data
BEST_PARAMS_FILE = "best_params.json"  # best hyperparameters, written by tune.py

# All experiments are logged to MLflow, stored in mlflow.db in the project root by default
# View them with: mlflow ui --backend-store-uri sqlite:///mlflow.db
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")

# ---------- Month split ----------
# Months 0-5 for cross-validation and tuning; months 6-7 are the final test, never used to choose
TRAIN_MONTHS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
TEST_MONTHS: tuple[int, ...] = (6, 7)
# Validation months of the 4 walk-forward folds: train 0-1 / validate 2, ..., train 0-4 / validate 5
VALID_MONTHS: tuple[int, ...] = (2, 3, 4, 5)

# ---------- Scoring rule ----------
# Wrongly block at most 5% of genuine customers, then catch as much fraud as possible
TARGET_FPR = 0.05

# ---------- Fairness groups ----------
# Used for evaluation only, never as a feature
AGE_GROUP_CUTOFF = 50

# ---------- Risk tiers ----------
# High-risk line: the threshold where the validation false positive rate is 5%
HIGH_RISK_FPR = TARGET_FPR
# Medium-risk line: the threshold where the validation false positive rate is 10%.
# The report leaves this value open; 10% is a default that can be changed
MEDIUM_RISK_FPR = 0.10

# ---------- Other ----------
RANDOM_STATE = 42
