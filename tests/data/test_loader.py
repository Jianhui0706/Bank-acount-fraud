import zipfile

import pandas as pd
import pytest

from fraud_detection.data import loader
from fraud_detection.data.schema import MONTH, RAW_FEATURES, TARGET
from fraud_detection.data.synthetic import make_fake_applications


@pytest.fixture()
def small_df():
    return make_fake_applications(n_rows=200, seed=1)


def test_reads_parquet_first(tmp_path, small_df):
    small_df.to_parquet(tmp_path / "base.parquet", index=False)
    out = loader.load_dataset("Base", data_dir=tmp_path)
    pd.testing.assert_frame_equal(out, small_df)


def test_reads_csv_from_archive_and_prepare_writes_parquet(tmp_path, small_df):
    with zipfile.ZipFile(tmp_path / "archive.zip", "w") as zf:
        zf.writestr("Base.csv", small_df.to_csv(index=False))
    out = loader.load_dataset("Base", data_dir=tmp_path)
    assert out.shape == small_df.shape

    loader.prepare(["Base"], data_dir=tmp_path)
    assert (tmp_path / "Base.csv").exists()
    assert (tmp_path / "base.parquet").exists()


def test_missing_files_give_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="archive.zip"):
        loader.load_dataset("Base", data_dir=tmp_path)


def test_unknown_dataset_name():
    with pytest.raises(ValueError):
        loader.load_dataset("Variant VI")


def test_parquet_names():
    assert loader.parquet_name("Base") == "base.parquet"
    assert loader.parquet_name("Variant III") == "variant_iii.parquet"


def test_split_drops_label_month_and_variant_extra_columns(small_df):
    # The extra x1 and x2 of Variant III and V are dropped before prediction
    df = small_df.assign(x1=0.5, x2=0.5)
    X, y, month = loader.split_features_target(df)
    assert list(X.columns) == RAW_FEATURES
    assert TARGET not in X.columns and MONTH not in X.columns
    assert "x1" not in X.columns and "x2" not in X.columns
    assert len(y) == len(month) == len(df)
