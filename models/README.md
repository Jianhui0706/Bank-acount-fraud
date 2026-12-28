# models/

Trained models go here. They are **not committed**. Created by `python -m fraud_detection.training.train_final` or notebook 04, and loaded once when the backend starts.

| File | Content |
|---|---|
| `model.joblib` | the selected model (preprocessing pipeline + model in one file) |
| `model_info.json` | version, thresholds, metrics of the three models, SHAP importance, fairness; served by `/model/info` |
| `sample_applications.parquet` | applications from the test months 6-7, served by `/sample` ("Load sample customer") |
