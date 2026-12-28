import numpy as np
import pandas as pd

from fraud_detection.validation.splits import WalkForwardSplit, split_train_test


def test_four_folds_match_plan_3_1_5():
    months = np.repeat(np.arange(8), 10)
    train_months = months[months <= 5]
    folds = list(WalkForwardSplit().split(groups=train_months))
    assert len(folds) == 4
    expected = [([0, 1], 2), ([0, 1, 2], 3), ([0, 1, 2, 3], 4), ([0, 1, 2, 3, 4], 5)]
    for (train_idx, valid_idx), (exp_train, exp_valid) in zip(folds, expected, strict=True):
        assert sorted(set(train_months[train_idx])) == exp_train
        assert set(train_months[valid_idx]) == {exp_valid}
        assert not set(train_idx) & set(valid_idx)


def test_training_always_before_validation():
    months = np.random.default_rng(0).integers(0, 6, 500)
    for train_idx, valid_idx in WalkForwardSplit().split(groups=months):
        assert months[train_idx].max() < months[valid_idx].min()


def test_test_months_never_used(fake_df):
    train, test = split_train_test(fake_df)
    assert set(train["month"]) <= {0, 1, 2, 3, 4, 5}
    assert set(test["month"]) <= {6, 7}
    assert len(train) + len(test) == len(fake_df)
    folds = list(WalkForwardSplit().split(groups=train["month"]))
    used = set(np.concatenate([np.concatenate(f) for f in folds]))
    assert used <= set(range(len(train)))


def test_describe():
    assert WalkForwardSplit().describe()[0] == {"fold": 1, "train_months": [0, 1], "valid_month": 2}


def test_works_with_pandas_series(fake_df):
    train, _ = split_train_test(fake_df)
    cv = WalkForwardSplit()
    assert cv.get_n_splits() == 4
    assert len(list(cv.split(train, groups=pd.Series(train["month"])))) == 4
