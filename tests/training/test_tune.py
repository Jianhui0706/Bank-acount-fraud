import json

from fraud_detection.model import MODELS
from fraud_detection.training.tune import load_best_params, save_best_params, tune_model


def test_tune_and_save_best_params(tmp_path, fake_train_test):
    studies = {
        name: tune_model(spec, fake_train_test, n_trials=2, experiment=None)
        for name, spec in MODELS.items()
    }
    summary = save_best_params(studies, tmp_path)
    assert set(summary["models"]) == set(MODELS)
    best = summary["best_model"]
    scores = {m: info["cv_recall_at_5fpr"] for m, info in summary["models"].items()}
    assert scores[best] == max(scores.values())  # selected by CV score, not by the test set
    assert load_best_params(tmp_path) == json.loads((tmp_path / "best_params.json").read_text())
