"""全项目共用的设置：路径、月份划分、随机种子、打分标准。

路径默认指向仓库根目录下的 data/ 和 models/，也可以用环境变量覆盖
（后端在 Docker 里运行时就是这样设置的）。
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------- 路径 ----------
PROJECT_ROOT = Path(os.getenv("FRAUD_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.getenv("FRAUD_DATA_DIR", PROJECT_ROOT / "data"))
MODEL_DIR = Path(os.getenv("FRAUD_MODEL_DIR", PROJECT_ROOT / "models"))
FIGURE_DIR = Path(os.getenv("FRAUD_FIGURE_DIR", PROJECT_ROOT / "reports" / "figures"))

# ---------- 数据库 ----------
# MySQL（docker compose up -d db）。默认值和 docker-compose.yml 一致
DATABASE_URL = os.getenv("DATABASE_URL", "mysql://fraud:fraud@127.0.0.1:3306/bank_fraud")

# models/ 里的文件名（train_final.py 写，inference/predictor.py 和后端读）
MODEL_FILE = "model.joblib"  # 预处理 Pipeline + 模型
INFO_FILE = "model_info.json"  # 版本、阈值、三模型指标、SHAP 重要性、公平性
SAMPLE_FILE = "sample_applications.parquet"  # /sample 用的 6–7 月测试集申请
BACKGROUND_FILE = "shap_background.parquet"  # SHAP 参照数据
BEST_PARAMS_FILE = "best_params.json"  # tune.py 写的最佳超参数

# 所有实验记录到 MLflow（3.3.4），默认存在项目根目录的 mlflow.db
# 查看：mlflow ui --backend-store-uri sqlite:///mlflow.db
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")

# ---------- 月份划分（3.1.5） ----------
# 0–5 月用来做交叉验证和调参，6–7 月留作最终测试，调参和选模型时始终不碰
TRAIN_MONTHS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
TEST_MONTHS: tuple[int, ...] = (6, 7)
# walk-forward 4 折的验证月份：训练 0–1 验证 2，训练 0–2 验证 3 …… 训练 0–4 验证 5
VALID_MONTHS: tuple[int, ...] = (2, 3, 4, 5)

# ---------- 打分标准（3.4.1） ----------
# 最多只能冤枉 5% 的正常客户，在这个前提下比谁抓到的骗子多
TARGET_FPR = 0.05

# ---------- 公平性分组（3.4.3） ----------
# 只在评估时用，不作为特征
AGE_GROUP_CUTOFF = 50

# ---------- 风险等级（1.3、3.4.2） ----------
# 高风险线：验证预测上误报率 5% 对应的阈值
HIGH_RISK_FPR = TARGET_FPR
# 中风险线：验证预测上误报率 10% 对应的阈值。计划书只写了「再定低 / 中的分界线」，
# 这个 10% 是我先放的默认值，第 3 天看了模型结果再定（工单 15）
MEDIUM_RISK_FPR = 0.10

# ---------- 其他 ----------
RANDOM_STATE = 42
