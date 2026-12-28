# models/

训练好的模型放在这里，**不进 Git**。由 `python -m fraud_detection.training.train_final` 生成，后端启动时加载一次。

| 文件 | 说明 |
| --- | --- |
| `model.joblib` | 最优模型（预处理 Pipeline + 模型，一个文件） |
| `model_info.json` | 版本、阈值、三模型指标、SHAP 重要性、年龄组误报率，供 `/model/info` 使用 |
| `sample_applications.parquet` | 从 6–7 月测试数据里抽出的申请，供 `/sample`（「载入示例顾客」）使用 |
