from fraud_detection.data import schema


def test_feature_counts_match_plan():
    # 32 columns = 30 features + fraud_bool + month; 5 categorical and 6 yes / no features
    assert len(schema.RAW_FEATURES) == 30
    assert len(schema.BASE_COLUMNS) == 32
    assert len(schema.CATEGORICAL_FEATURES) == 5
    assert len(schema.BINARY_FEATURES) == 6
    assert len(schema.NEGATIVE_AS_MISSING) == 6


def test_teller_and_system_features_cover_all_30():
    # Teller 10 items + system 20 items = exactly the 30 features, no duplicates
    assert len(schema.TELLER_FEATURES) == 10
    assert len(schema.SYSTEM_FEATURES) == 20
    assert set(schema.TELLER_FEATURES) | set(schema.SYSTEM_FEATURES) == set(schema.RAW_FEATURES)
    assert set(schema.TELLER_OPTIONAL_FEATURES) <= set(schema.TELLER_FEATURES)


def test_label_and_month_are_not_features():
    assert schema.TARGET not in schema.RAW_FEATURES
    assert schema.MONTH not in schema.RAW_FEATURES
