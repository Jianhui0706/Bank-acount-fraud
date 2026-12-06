"""读数据：Base.csv 和 5 个 Variant（计划书 1.2、#03）。

优先读 data/ 下的 Parquet（快），没有就读 CSV，再没有就直接从 archive.zip 里读。

命令行用法（在项目根目录）：
    python -m fraud_detection.data.loader          # 解压 Base.csv 并另存 base.parquet
    python -m fraud_detection.data.loader --all    # 连同 Variant I–V 一起转成 Parquet
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

from fraud_detection import config
from fraud_detection.data.schema import MONTH, RAW_FEATURES, TARGET, VARIANT_EXTRA_COLUMNS

ARCHIVE_NAME = "archive.zip"

# 数据集名 → 压缩包里的 CSV 文件名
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
    """Base → base.parquet，Variant III → variant_iii.parquet"""
    return dataset.lower().replace(" ", "_") + ".parquet"


def load_dataset(dataset: str = "Base", data_dir: Path | None = None) -> pd.DataFrame:
    """读一个数据集，返回原始的 DataFrame（32 或 34 列，不做任何处理）。"""
    if dataset not in DATASET_FILES:
        raise ValueError(f"未知数据集 {dataset!r}，可选：{list(DATASET_FILES)}")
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
        f"在 {data_dir} 里没找到 {parquet_path.name}、{csv_path.name} 或 {ARCHIVE_NAME}。"
        "请把 Kaggle 下载的 archive.zip 放到 data/，再运行 python -m fraud_detection.data.loader"
    )


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """拆成 X（30 个原始特征）、y（fraud_bool）、month。

    Variant III、V 多出的 x1、x2 在这里被去掉，因为只取 RAW_FEATURES 这 30 列。
    """
    missing = [c for c in [*RAW_FEATURES, TARGET, MONTH] if c not in df.columns]
    if missing:
        raise KeyError(f"数据里缺少这些列：{missing}")
    X = df[RAW_FEATURES].copy()
    y = df[TARGET].astype(int)
    month = df[MONTH].astype(int)
    return X, y, month


def prepare(datasets: list[str], data_dir: Path | None = None) -> None:
    """把压缩包里的 CSV 转成 Parquet；Base 另外把 CSV 解压出来（#03 的验收标准）。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    archive = data_dir / ARCHIVE_NAME
    if not archive.exists():
        raise FileNotFoundError(f"请先把 Kaggle 下载的 {ARCHIVE_NAME} 放到 {data_dir}")

    with zipfile.ZipFile(archive) as zf:
        for dataset in datasets:
            csv_name = DATASET_FILES[dataset]
            if dataset == "Base" and not (data_dir / csv_name).exists():
                zf.extract(csv_name, data_dir)
                print(f"已解压 {csv_name}")
            with zf.open(csv_name) as f:
                df = pd.read_csv(f)
            out = data_dir / parquet_name(dataset)
            df.to_parquet(out, index=False)
            extra = [c for c in VARIANT_EXTRA_COLUMNS if c in df.columns]
            fraud_rate = df[TARGET].mean() * 100
            print(
                f"{dataset}: {len(df):,} 行 × {df.shape[1]} 列，欺诈占比 {fraud_rate:.2f}%"
                + (f"，多出 {extra}" if extra else "")
                + f" → {out.name}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="把 archive.zip 里的数据转成 Parquet")
    parser.add_argument("--all", action="store_true", help="连同 Variant I–V 一起处理")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    prepare(list(DATASET_FILES) if args.all else ["Base"], args.data_dir)


if __name__ == "__main__":
    main()
