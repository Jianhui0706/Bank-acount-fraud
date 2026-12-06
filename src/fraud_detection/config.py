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

# ---------- 其他 ----------
RANDOM_STATE = 42
