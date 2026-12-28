# Backend image. Build in the project root: docker compose build api
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FRAUD_MODEL_DIR=/srv/models

WORKDIR /srv

# Modelling code and dependencies first (preprocessing is the same code as in training)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[api]"

# Then the backend. Model files are not in the image; docker compose mounts the local models/
COPY api/app ./app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
