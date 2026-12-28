import numpy as np
import pytest

from fraud_detection.validation.metrics import (
    pr_auc,
    rates_at_threshold,
    recall_at_fpr,
    score_report,
    threshold_at_fpr,
)


def test_hand_computed_example():
    # 20 genuine (scores 0.00-0.19) + 2 fraud (0.185 and 0.50)
    # FPR <= 5% allows 1 blocked genuine customer: threshold 0.185 blocks 1 (0.19) and catches 2
    y = np.array([0] * 20 + [1, 1])
    s = np.concatenate([np.arange(20) / 100, [0.185, 0.50]])
    assert recall_at_fpr(y, s) == pytest.approx(1.0)
    assert threshold_at_fpr(y, s) == pytest.approx(0.185)
    # With an FPR limit of 0, only the fraud scoring above every genuine customer is caught
    assert recall_at_fpr(y, s, max_fpr=0.0) == pytest.approx(0.5)


def test_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.05).astype(int)
    assert recall_at_fpr(y, y.astype(float)) == pytest.approx(1.0)
    assert pr_auc(y, y.astype(float)) == pytest.approx(1.0)
    random_recall = recall_at_fpr(y, rng.random(5_000))
    assert random_recall < 0.2  # random scores give only about 5%


def test_threshold_respects_fpr_limit():
    rng = np.random.default_rng(1)
    y = (rng.random(10_000) < 0.02).astype(int)
    s = rng.random(10_000) + y * 0.5
    threshold = threshold_at_fpr(y, s, max_fpr=0.05)
    rates = rates_at_threshold(y, s, threshold)
    assert rates["fpr"] <= 0.05
    assert rates["recall"] == pytest.approx(recall_at_fpr(y, s, max_fpr=0.05))


def test_score_report_keys():
    y = np.array([0, 0, 0, 1])
    report = score_report(y, np.array([0.1, 0.2, 0.3, 0.9]))
    assert set(report) == {"recall_at_5fpr", "pr_auc", "threshold_at_5fpr", "fpr_at_threshold"}


def test_single_class_raises():
    with pytest.raises(ValueError):
        recall_at_fpr(np.zeros(5), np.arange(5))
