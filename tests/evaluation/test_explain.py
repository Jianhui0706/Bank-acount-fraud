import pytest

from fraud_detection.evaluation.explain import ShapExplainer, feature_label, source_feature
from fraud_detection.model import MODELS, get_model


def test_source_feature_merging():
    assert source_feature("housing_status_BA", merge_indicators=False) == "housing_status"
    assert source_feature("housing_status", merge_indicators=False) == "housing_status"
    col = "prev_address_months_count_is_missing"
    assert source_feature(col, merge_indicators=False) == col
    assert source_feature(col, merge_indicators=True) == "prev_address_months_count"
    assert (
        source_feature("device_distinct_emails_8w", merge_indicators=True)
        == "device_distinct_emails_8w"
    )
    assert feature_label(col) == "Months at previous address (is missing)"


@pytest.mark.parametrize("name", list(MODELS))
def test_top5_reasons_and_global_importance(fake_train_test, name):
    data = fake_train_test
    pipeline = get_model(name).build_pipeline().fit(data.X_train, data.y_train)
    explainer = ShapExplainer(pipeline, data.X_train.head(200))
    reasons = explainer.top_reasons(data.X_test.head(3), k=5)
    assert len(reasons) == 3 and all(len(r) == 5 for r in reasons)
    first = reasons[0]
    assert [r["shap"] for r in first] == sorted((r["shap"] for r in first), reverse=True)
    assert all(not r["feature"].endswith("_is_missing") for r in first)  # merged back
    importance = explainer.global_importance(data.X_test.head(200))
    assert not any(f.startswith("housing_status_") for f in importance["feature"])
