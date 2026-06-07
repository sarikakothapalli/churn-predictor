"""
preprocess.py
-------------
Loads raw Telco churn CSV, cleans it, engineers features,
encodes categoricals, and saves a processed CSV ready for modelling.

Usage:
    python src/preprocess.py
"""

import pandas as pd
import numpy as np
import os

RAW_PATH = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_PATH = "data/processed/clean_churn.csv"


def load_data(path: str) -> pd.DataFrame:
    # FIX 1: Use the `path` argument instead of a hardcoded Windows absolute path
    df = pd.read_csv(path)
    print(f"[preprocess] Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges is stored as string with spaces — coerce to float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isna().sum()
    print(f"[preprocess] TotalCharges: {n_missing} missing values filled with median.")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Drop customerID — not a predictive feature
    df.drop("customerID", axis=1, inplace=True)

    # Encode target: Yes → 1, No → 0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    print(f"[preprocess] Churn distribution:\n{df['Churn'].value_counts()}\n")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Average monthly spend (avoids division by zero for tenure=0)
    df["avg_monthly_spend"] = df["TotalCharges"] / (df["tenure"] + 1)

    # Flag new customers (tenure under 6 months)
    df["is_new_customer"] = (df["tenure"] < 6).astype(int)

    # Flag long-term customers (tenure over 24 months)
    df["is_loyal_customer"] = (df["tenure"] > 24).astype(int)

    # Charge per service — proxy for value perception
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
    ]
    # Count services the customer actually has (not "No" and not "No internet service")
    df["num_services"] = df[service_cols].apply(
        lambda row: sum(1 for v in row if v not in ("No", "No internet service", "No phone service")),
        axis=1,
    )
    df["charge_per_service"] = df["MonthlyCharges"] / (df["num_services"] + 1)

    print(f"[preprocess] Feature engineering complete. New features: "
          f"avg_monthly_spend, is_new_customer, is_loyal_customer, num_services, charge_per_service")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    print(f"[preprocess] One-hot encoding {len(cat_cols)} categorical columns: {cat_cols}")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    print(f"[preprocess] Shape after encoding: {df.shape}")
    return df


def run_pipeline():
    os.makedirs("data/processed", exist_ok=True)

    # FIX 2: Pass the correct relative RAW_PATH, not a hardcoded Windows path
    df = load_data(RAW_PATH)
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_categoricals(df)

    # FIX 3: Save to the correct file path, not a directory path
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"\n[preprocess] Saved processed data → {PROCESSED_PATH}")
    return df


if __name__ == "__main__":
    run_pipeline()