from fraud_detection.evaluation.net_benefit import benefit_counts, net_benefit
from fraud_detection.evaluation.thresholds import RiskThresholds


def test_counts_and_formula():
    thresholds = RiskThresholds(medium=0.5, high=0.8, medium_fpr=0.1, high_fpr=0.05)
    y = [1, 1, 0, 0, 1, 0]
    scores = [0.9, 0.8, 0.85, 0.6, 0.55, 0.1]
    counts = benefit_counts(y, scores, thresholds)
    assert counts == {"blocked_fraud": 2, "blocked_good": 1, "manual_review": 5}
    assert net_benefit(counts, fraud_loss=1000, false_block_loss=100, review_cost=10) == 1850
