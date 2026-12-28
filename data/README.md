# data/

The raw data goes here. It is **not committed** (see `.gitignore`).

1. Download the Bank Account Fraud dataset from Kaggle and put `archive.zip` in this folder.
2. Run in the project root:

   ```bash
   python -m fraud_detection.data.loader            # extract Base.csv and save base.parquet
   python -m fraud_detection.data.loader --all      # also Variant I-V (compared in notebook 01, used for testing at the end of notebook 04)
   ```

Afterwards this folder contains:

| File | Content |
|---|---|
| `archive.zip` | the download (6 CSVs with 1,000,000 rows each) |
| `Base.csv` | the raw data used for analysis and modelling, 32 columns; loaded into MySQL with `python -m fraud_detection.database.load` |
| `base.parquet` | the same data as Parquet, faster to read, used by default |
| `variant_i.parquet` ... `variant_v.parquet` | the 5 other datasets (only with `--all`) |
