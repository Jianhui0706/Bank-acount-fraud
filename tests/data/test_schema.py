from fraud_detection.data import schema


def test_feature_counts_match_plan():
    # 1.2：32 列 = 30 个特征 + fraud_bool + month；5 个类别特征，6 个是 / 否特征
    assert len(schema.RAW_FEATURES) == 30
    assert len(schema.BASE_COLUMNS) == 32
    assert len(schema.CATEGORICAL_FEATURES) == 5
    assert len(schema.BINARY_FEATURES) == 6
    assert len(schema.NEGATIVE_AS_MISSING) == 6


def test_teller_and_system_features_cover_all_30():
    # 2.2：柜员填 10 项，系统带入 20 项，合起来正好是 30 个特征，不重复
    assert len(schema.TELLER_FEATURES) == 10
    assert len(schema.SYSTEM_FEATURES) == 20
    assert set(schema.TELLER_FEATURES) | set(schema.SYSTEM_FEATURES) == set(schema.RAW_FEATURES)
    assert set(schema.TELLER_OPTIONAL_FEATURES) <= set(schema.TELLER_FEATURES)


def test_label_and_month_are_not_features():
    assert schema.TARGET not in schema.RAW_FEATURES
    assert schema.MONTH not in schema.RAW_FEATURES
