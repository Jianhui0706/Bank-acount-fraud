from fraud_detection.data.synthetic import make_fake_applications
from fraud_detection.evaluation.variants import evaluate_variants


def test_variants_table(tmp_path, trained_model_dir):
    # Variant III 多出 x1、x2，预测前去掉
    make_fake_applications(3_000, seed=11).to_parquet(tmp_path / "base.parquet")
    make_fake_applications(3_000, seed=12).assign(x1=0.1, x2=0.2).to_parquet(
        tmp_path / "variant_iii.parquet"
    )
    table = evaluate_variants(trained_model_dir, tmp_path, datasets=["Base", "Variant III"])
    assert table["dataset"].tolist() == ["Base", "Variant III"]
    for col in (
        "recall_at_5fpr",
        "pr_auc",
        "fpr_at_base_threshold",
        "fpr_age_<50",
        "fpr_age_≥50",
        "fpr_ratio",
    ):
        assert col in table.columns
