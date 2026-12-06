# 后端镜像（计划书 2.3、工单 23）。在项目根目录构建：docker compose build api
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FRAUD_MODEL_DIR=/srv/models

WORKDIR /srv

# 先装建模代码和依赖（预处理和训练时是同一份代码）
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[api]"

# 再放后端代码。模型文件不打进镜像，由 docker compose 把本机的 models/ 挂进来
COPY api/app ./app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
