"""Load the cleaned dataset and the churn risk report into MySQL.

Usage:
    set DB_USER, DB_PASSWORD, DB_HOST, DB_NAME (or edit the defaults below)
    python db_load.py
"""
import os

import pandas as pd
from sqlalchemy import create_engine, text

DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "3307")
DB_NAME = os.getenv("DB_NAME", "fintech_churn")

# Create the database if it does not exist
root_engine = create_engine(f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/")
with root_engine.connect() as conn:
    conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {DB_NAME}"))

engine = create_engine(f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}")

cleaned = pd.read_csv("fintech_after_eda.csv")
cleaned.to_sql("customers_cleaned", engine, if_exists="replace", index=False, chunksize=5000)
print("customers_cleaned rows:", len(cleaned))

if os.path.exists("customer_churn_risk_report.csv"):
    report = pd.read_csv("customer_churn_risk_report.csv")
    report.to_sql("churn_risk_report", engine, if_exists="replace", index=False, chunksize=5000)
    print("churn_risk_report rows:", len(report))

with engine.connect() as conn:
    print(pd.read_sql("SELECT risk_category, COUNT(*) AS customers, AVG(actual_churn) AS churn_rate "
                      "FROM churn_risk_report GROUP BY risk_category", conn))
