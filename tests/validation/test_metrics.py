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
    # 20 个正常（分数 0.00–0.19）+ 2 个欺诈（0.185 和 0.50）
    # 误报率 ≤ 5% 意味着最多冤枉 1 个正常客户：阈值 0.185 时冤枉 1 个（0.19），抓到 2 个
    y = np.array([0] * 20 + [1, 1])
    s = np.concatenate([np.arange(20) / 100, [0.185, 0.50]])
    assert recall_at_fpr(y, s) == pytest.approx(1.0)
    assert threshold_at_fpr(y, s) == pytest.approx(0.185)
    # 误报率上限 0 时，只能抓到分数高于所有正常客户的那 1 个
    assert recall_at_fpr(y, s, max_fpr=0.0) == pytest.approx(0.5)


def test_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.05).astype(int)
    assert recall_at_fpr(y, y.astype(float)) == pytest.approx(1.0)
    assert pr_auc(y, y.astype(float)) == pytest.approx(1.0)
    random_recall = recall_at_fpr(y, rng.random(5_000))
    assert random_recall < 0.2  # 随机打分大约只有 5%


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
