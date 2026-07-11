"""
predict.py
-----------
Loads the trained best model and scores new applicant(s) for creditworthiness.

Usage (example applicant already included as demo):
    python src/predict.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from feature_engineering import engineer_features, get_feature_lists

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_credit_model.pkl"


def score_applicants(applicants_df: pd.DataFrame) -> pd.DataFrame:
    """
    applicants_df: raw applicant data with the same columns as the
    original dataset (minus the target column).
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python src/train_model.py` first."
        )

    pipeline = joblib.load(MODEL_PATH)
    numeric_features, categorical_features, _ = get_feature_lists()

    df = engineer_features(applicants_df)
    X = df[numeric_features + categorical_features]

    proba = pipeline.predict_proba(X)[:, 1]
    pred = pipeline.predict(X)

    result = applicants_df.copy()
    result["predicted_creditworthy"] = pred
    result["creditworthiness_score"] = (proba * 100).round(1)  # 0-100 style credit score
    result["risk_tier"] = pd.cut(
        proba,
        bins=[-0.01, 0.3, 0.5, 0.7, 1.01],
        labels=["High Risk", "Elevated Risk", "Moderate Risk", "Low Risk"],
    )
    return result


DEMO_APPLICANTS = pd.DataFrame([
    {
        "age": 34, "annual_income": 720000, "employment_length_years": 6,
        "home_ownership": "MORTGAGE", "loan_purpose": "debt_consolidation",
        "loan_amount": 200000, "existing_loans": 1, "credit_history_length_years": 10,
        "monthly_debt": 12000, "monthly_income": 60000, "debt_to_income_ratio": 0.2,
        "late_payments_last_2yrs": 0, "credit_utilization": 0.25,
        "num_credit_inquiries": 1, "savings_balance": 150000,
    },
    {
        "age": 23, "annual_income": 300000, "employment_length_years": 1,
        "home_ownership": "RENT", "loan_purpose": "medical",
        "loan_amount": 100000, "existing_loans": 3, "credit_history_length_years": 2,
        "monthly_debt": 15000, "monthly_income": 25000, "debt_to_income_ratio": 0.6,
        "late_payments_last_2yrs": 3, "credit_utilization": 0.85,
        "num_credit_inquiries": 5, "savings_balance": 5000,
    },
])


if __name__ == "__main__":
    scored = score_applicants(DEMO_APPLICANTS)
    print(scored[[
        "age", "annual_income", "debt_to_income_ratio",
        "predicted_creditworthy", "creditworthiness_score", "risk_tier"
    ]].to_string(index=False))
