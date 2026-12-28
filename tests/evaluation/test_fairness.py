import pytest

from fraud_detection.evaluation.fairness import age_group, fpr_by_age_group


def test_age_groups():
    assert age_group([20, 40, 50, 90]).tolist() == ["<50", "<50", "≥50", "≥50"]


def test_hand_computed_fpr_by_group():
    # <50: 4 genuine, 1 false positive = 25%; >=50: 2 genuine, 1 false positive = 50%
    y = [0, 0, 0, 0, 1, 0, 0, 1]
    scores = [0.9, 0.1, 0.1, 0.1, 0.9, 0.9, 0.1, 0.9]
    ages = [20, 30, 40, 40, 30, 60, 70, 80]
    out = fpr_by_age_group(y, scores, ages, threshold=0.5)
    groups = {g["group"]: g for g in out["groups"]}
    assert groups["<50"]["fpr"] == pytest.approx(0.25)
    assert groups["≥50"]["fpr"] == pytest.approx(0.5)
    assert out["fpr_ratio"] == pytest.approx(0.5)
