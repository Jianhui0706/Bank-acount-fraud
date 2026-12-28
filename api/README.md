# api/ backend (FastAPI + MySQL)

The trained model in `models/` is loaded once at startup; requests only predict.

```
api/
├── Dockerfile
├── app/
│   ├── main.py          creates the app; loads the model and creates tables at startup
│   ├── settings.py      DATABASE_URL, model folder, allowed frontend addresses (environment variables)
│   ├── schemas.py       Pydantic validation of input and output (30 features + channel)
│   ├── dependencies.py  hands the model and database objects to the endpoints
│   ├── routers/         one file per endpoint
│   │   ├── health.py        GET  /health
│   │   ├── predict.py       POST /predict
│   │   ├── model_info.py    GET  /model/info
│   │   ├── predictions.py   GET  /predictions
│   │   └── sample.py        GET  /sample
│   └── db/
│       └── repository.py    INSERT / SELECT in plain SQL (tables: src/fraud_detection/database/sql/)
└── tests/               pytest: endpoints, input validation, database reads and writes
```

## Run

```bash
# Option 1: docker compose (project root), starts the backend and MySQL
docker compose up --build
# API documentation http://localhost:8000/docs

# Option 2: run the backend directly (needs a MySQL, e.g. only the db service of compose)
docker compose up -d db
uvicorn app.main:app --app-dir api --reload
```

## Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | is the model loaded, is the database reachable |
| `/predict` | POST | `{"channel": "Branch" or "Online", "features": {30 features}}` -> risk score, risk level, recommendation, top 5 reasons; the result is stored in the predictions table |
| `/model/info` | GET | model_info.json from training (metrics of the three models, thresholds, threshold curve, SHAP importance, fairness) |
| `/predictions` | GET | recent assessments; parameters `limit` (default 20), `risk_level` (Low / Medium / High), `date_from`, `date_to` |
| `/sample` | GET | one application from the test months 6-7 ("Load sample customer" button) |

The four items a teller may leave blank (`intended_balcon_amount`, `current_address_months_count`, `prev_address_months_count`, `bank_months_count`) are sent as `null` and treated as missing.

## Tests

```bash
pytest api/tests                                   # endpoint tests with an in-memory database
docker compose up -d db
docker compose exec db mysql -uroot -proot -e "CREATE DATABASE IF NOT EXISTS fraud_test; GRANT ALL ON fraud_test.* TO 'fraud'@'%'"
TEST_DATABASE_URL=mysql://fraud:fraud@127.0.0.1:3306/fraud_test pytest api/tests tests/database   # plus real MySQL reads and writes
```

These tests empty the tables: never point `TEST_DATABASE_URL` to a database with useful data.
