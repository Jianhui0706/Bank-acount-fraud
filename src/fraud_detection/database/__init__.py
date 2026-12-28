"""MySQL database: create tables, load data, read data, store model metrics.

sql/01_star_schema.sql    star schema: fact_application + 6 dim_* tables
sql/02_model_tables.sql   model versions, model metrics, prediction records
connection.py             connect and create tables
load.py                   Base -> preprocess and curate -> load the star schema
queries.py                read training / test data, run read-only queries
results.py                write model metrics back to the database
"""

from fraud_detection.database.connection import connect, create_tables

__all__ = ["connect", "create_tables"]
