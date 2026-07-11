"""
feature_engineering.py
-----------------------
Cleans raw credit data and engineers features used for model training.

Key engineered features:
    - debt_to_income_ratio (recomputed/validated)
    - credit_utilization_bucket
    - income_per_dependent-style ratios
    - loan_to_income_ratio
    - is_long_credit_history (binary flag)
    - risk_flags (count of risky behaviors combined)
"""

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_length_years",
    "loan_amount",
    "existing_loans",
    "credit_history_length_years",
    "monthly_debt",
    "monthly_income",
    "debt_to_income_ratio",
    "late_payments_last_2yrs",
    "credit_utilization",
    "num_credit_inquiries",
    "savings_balance",
    "loan_to_income_ratio",
    "savings_to_income_ratio",
    "risk_flag_count",
]

CATEGORICAL_FEATURES = ["home_ownership", "loan_purpose"]

TARGET = "creditworthy"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Handle missing values (median/mode imputation) -----------------
    for col in ["employment_length_years", "savings_balance", "credit_history_length_years"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # --- Recompute ratios safely (avoid div-by-zero) ---------------------
    df["monthly_income"] = df["monthly_income"].replace(0, np.nan)
    df["debt_to_income_ratio"] = (df["monthly_debt"] / df["monthly_income"]).round(3)
    df["debt_to_income_ratio"] = df["debt_to_income_ratio"].fillna(df["debt_to_income_ratio"].median())

    df["loan_to_income_ratio"] = (df["loan_amount"] / df["annual_income"]).round(3)
    df["savings_to_income_ratio"] = (df["savings_balance"] / df["annual_income"]).round(3)

    # --- Binary / bucket features -----------------------------------
    df["is_long_credit_history"] = (df["credit_history_length_years"] >= 7).astype(int)
    df["high_utilization"] = (df["credit_utilization"] >= 0.7).astype(int)
    df["has_late_payments"] = (df["late_payments_last_2yrs"] > 0).astype(int)

    # --- Combined risk flag count (simple rule-based engineered feature) -
    df["risk_flag_count"] = (
        (df["debt_to_income_ratio"] > 0.4).astype(int)
        + (df["credit_utilization"] > 0.7).astype(int)
        + (df["late_payments_last_2yrs"] > 1).astype(int)
        + (df["num_credit_inquiries"] > 3).astype(int)
        + (df["existing_loans"] > 3).astype(int)
    )

    df["monthly_income"] = df["monthly_income"].fillna(df["annual_income"] / 12)

    return df


def get_feature_lists():
    return NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET
