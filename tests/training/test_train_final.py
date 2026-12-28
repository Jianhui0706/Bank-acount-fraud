import json

import joblib

from fraud_detection import config


def test_saves_everything_the_backend_needs(trained_model_dir):
    for name in (config.MODEL_FILE, config.INFO_FILE, config.SAMPLE_FILE, config.BACKGROUND_FILE):
        assert (trained_model_dir / name).exists()
    pipeline = joblib.load(trained_model_dir / config.MODEL_FILE)
    assert list(pipeline.named_steps) == ["preprocess", "model"]


def test_model_info_contents(trained_model_dir):
    info = json.loads((trained_model_dir / config.INFO_FILE).read_text())
    assert [m["name"] for m in info["models"]] == [
        "logistic_regression",
        "random_forest",
        "xgboost",
    ]
    # The best model is selected by cross-validation
    cv_scores = {m["name"]: m["cv"]["recall_at_5fpr"] for m in info["models"]}
    assert info["best_model"] == max(cv_scores, key=cv_scores.get)
    t = info["thresholds"]
    assert t["medium"] <= t["high"]
    assert [g["group"] for g in info["fairness"]["groups"]] == ["<50", "≥50"]
    assert len(info["shap_importance"]) > 0
    assert info["data"]["test_months"] == [6, 7]
    curve = info["threshold_curve"]
    assert curve[0]["threshold"] < curve[-1]["threshold"]
    assert curve[0]["recall"] >= curve[-1]["recall"]  # higher threshold, lower recall
    assert len(info["features"]["teller"]) == 10 and len(info["features"]["system"]) == 20
