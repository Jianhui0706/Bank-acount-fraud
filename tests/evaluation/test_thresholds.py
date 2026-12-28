import numpy as np
import pytest

from fraud_detection.evaluation.thresholds import DECISIONS, fit_thresholds, threshold_curve


def _data():
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.03).astype(int)
    s = rng.random(5_000) * 0.7 + y * 0.3
    return y, s


def test_high_line_is_stricter_than_medium_line():
    y, s = _data()
    t = fit_thresholds(y, s, high_fpr=0.05, medium_fpr=0.10)
    assert t.medium < t.high
    assert t.level(t.high) == "High"
    assert t.level((t.medium + t.high) / 2) == "Medium"
    assert t.level(t.medium - 1e-9) == "Low"


def test_medium_fpr_must_be_larger():
    y, s = _data()
    with pytest.raises(ValueError):
        fit_thresholds(y, s, high_fpr=0.10, medium_fpr=0.05)


def test_decisions_follow_plan():
    # One recommendation per risk level
    assert DECISIONS == {"Low": "Approve", "Medium": "Manual review", "High": "Decline for now"}


def test_curve_is_monotonic():
    y, s = _data()
    curve = threshold_curve(y, s, n_points=21)
    recalls = [p["recall"] for p in curve]
    fprs = [p["fpr"] for p in curve]
    assert recalls == sorted(recalls, reverse=True)
    assert fprs == sorted(fprs, reverse=True)


def test_curve_contains_risk_lines():
    y, s = _data()
    t = fit_thresholds(y, s)
    curve = threshold_curve(y, s, n_points=11, include=(t.medium, t.high))
    assert {t.medium, t.high} <= {p["threshold"] for p in curve}
