# data/

原始数据放在这里，**不进 Git**（见 `.gitignore`）。

1. 从 Kaggle 下载 Bank Account Fraud 数据集，把 `archive.zip` 放到这个文件夹。
2. 在项目根目录运行：

   ```bash
   python -m fraud_detection.data.loader            # 解压 Base.csv 并另存 base.parquet
   python -m fraud_detection.data.loader --all      # 连同 Variant I–V 一起（第 6 天后期优化用）
   ```

运行后这里会有：

| 文件 | 说明 |
| --- | --- |
| `archive.zip` | 下载的压缩包（6 个 CSV，各 100 万行） |
| `Base.csv` | 建模用的原始数据，32 列；清洗、整理后载入 MySQL（`python -m fraud_detection.database.load`） |
| `base.parquet` | 同一份数据的 Parquet 版本，读得更快，代码默认读它 |
| `variant_i.parquet` … `variant_v.parquet` | 后期优化用（`--all` 才会生成） |
