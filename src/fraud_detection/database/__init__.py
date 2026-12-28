"""MySQL 数据库（报告 2.5）：建表、载入、取数、写入模型指标。

sql/01_star_schema.sql    星型模型：fact_application + 6 张 dim_*
sql/02_model_tables.sql   模型版本、模型指标、预测记录
connection.py             连接和建表
load.py                   Base → 清洗、整理 → 载入星型模型
queries.py                从数据库读训练 / 测试数据，运行只读查询
results.py                把模型指标写回数据库
"""

from fraud_detection.database.connection import connect, create_tables

__all__ = ["connect", "create_tables"]
