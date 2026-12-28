"""Load the data: Base.csv and the 5 Variants.

Reads the Parquet file in data/ first (fast), then the CSV, then archive.zip directly.

Command line (in the project root):
    python -m fraud_detection.data.loader          # extract Base.csv and save base.parquet
    python -m fraud_detection.data.loader --all    # also convert Variant I-V to Parquet
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

from fraud_detection import config
from fraud_detection.data.schema import MONTH, RAW_FEATURES, TARGET, VARIANT_EXTRA_COLUMNS

ARCHIVE_NAME = "archive.zip"

# Dataset name -> CSV file name in the archive
DATASET_FILES: dict[str, str] = {
    "Base": "Base.csv",
    "Variant I": "Variant I.csv",
    "Variant II": "Variant II.csv",
    "Variant III": "Variant III.csv",
    "Variant IV": "Variant IV.csv",
    "Variant V": "Variant V.csv",
}
VARIANTS: list[str] = [name for name in DATASET_FILES if name != "Base"]


def parquet_name(dataset: str) -> str:
    """Base -> base.parquet, Variant III -> variant_iii.parquet"""
    return dataset.lower().replace(" ", "_") + ".parquet"


def load_dataset(dataset: str = "Base", data_dir: Path | None = None) -> pd.DataFrame:
    """Load one dataset as the raw DataFrame (32 or 34 columns, nothing changed)."""
    if dataset not in DATASET_FILES:
        raise ValueError(f"Unknown dataset {dataset!r}, choose from {list(DATASET_FILES)}")
    data_dir = Path(data_dir or config.DATA_DIR)

    parquet_path = data_dir / parquet_name(dataset)
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    csv_path = data_dir / DATASET_FILES[dataset]
    if csv_path.exists():
        return pd.read_csv(csv_path)

    archive = data_dir / ARCHIVE_NAME
    if archive.exists():
        with zipfile.ZipFile(archive) as zf, zf.open(DATASET_FILES[dataset]) as f:
            return pd.read_csv(f)

    raise FileNotFoundError(
        f"Could not find {parquet_path.name}, {csv_path.name} or {ARCHIVE_NAME} in {data_dir}. "
        "Put archive.zip from Kaggle in data/, then run python -m fraud_detection.data.loader"
    )


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Split into X (30 raw features), y (fraud_bool) and month.

    The extra x1 and x2 of Variant III and V are dropped here, because only RAW_FEATURES are kept.
    """
    missing = [c for c in [*RAW_FEATURES, TARGET, MONTH] if c not in df.columns]
    if missing:
        raise KeyError(f"The data is missing these columns: {missing}")
    X = df[RAW_FEATURES].copy()
    y = df[TARGET].astype(int)
    month = df[MONTH].astype(int)
    return X, y, month


def prepare(datasets: list[str], data_dir: Path | None = None) -> None:
    """Convert the CSVs in the archive to Parquet; Base is also extracted as a CSV."""
    data_dir = Path(data_dir or config.DATA_DIR)
    archive = data_dir / ARCHIVE_NAME
    if not archive.exists():
        raise FileNotFoundError(f"Put {ARCHIVE_NAME} from Kaggle in {data_dir} first")

    with zipfile.ZipFile(archive) as zf:
        for dataset in datasets:
            csv_name = DATASET_FILES[dataset]
            if dataset == "Base" and not (data_dir / csv_name).exists():
                zf.extract(csv_name, data_dir)
                print(f"Extracted {csv_name}")
            with zf.open(csv_name) as f:
                df = pd.read_csv(f)
            out = data_dir / parquet_name(dataset)
            df.to_parquet(out, index=False)
            extra = [c for c in VARIANT_EXTRA_COLUMNS if c in df.columns]
            fraud_rate = df[TARGET].mean() * 100
            print(
                f"{dataset}: {len(df):,} rows x {df.shape[1]} columns, fraud share {fraud_rate:.2f}%"
                + (f", extra columns {extra}" if extra else "")
                + f" -> {out.name}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert the data in archive.zip to Parquet")
    parser.add_argument("--all", action="store_true", help="also process Variant I-V")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    prepare(list(DATASET_FILES) if args.all else ["Base"], args.data_dir)


if __name__ == "__main__":
    main()
