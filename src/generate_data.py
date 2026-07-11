"""
generate_data.py
-----------------
Generates a realistic synthetic credit-scoring dataset and saves it to
data/credit_data.csv

Since publishing real financial/credit bureau data is sensitive and hard to
obtain, this script creates a synthetic dataset that mimics the structure and
statistical relationships found in real-world credit datasets (similar in
spirit to the German Credit / Kaggle "Give Me Some Credit" datasets).

Run:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_STATE = 42
N_SAMPLES = 5000

def generate_credit_dataset(n_samples: int = N_SAMPLES, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    # --- Demographic / base features -----------------------------------
    age = rng.integers(21, 70, size=n_samples)
    annual_income = rng.lognormal(mean=10.8, sigma=0.55, size=n_samples).round(2)  # skewed income
    employment_length = rng.integers(0, 40, size=n_samples)  # years employed

    # --- Financial history features -------------------------------------
    existing_loans = rng.integers(0, 6, size=n_samples)
    credit_history_length = np.clip(age - rng.integers(18, 25, size=n_samples), 0, None)

    monthly_debt = np.clip(
        (annual_income / 12) * rng.uniform(0.02, 0.55, size=n_samples), 0, None
    ).round(2)

    monthly_income = (annual_income / 12).round(2)
    debt_to_income = (monthly_debt / monthly_income).round(3)

    late_payments_last_2yrs = rng.poisson(lam=0.6, size=n_samples)
    credit_utilization = np.clip(rng.normal(0.35, 0.2, size=n_samples), 0, 1).round(3)
    num_credit_inquiries = rng.poisson(lam=1.2, size=n_samples)

    savings_balance = np.clip(
        rng.lognormal(mean=8.5, sigma=1.1, size=n_samples), 0, None
    ).round(2)

    home_ownership = rng.choice(
        ["RENT", "MORTGAGE", "OWN"], size=n_samples, p=[0.4, 0.4, 0.2]
    )
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "car", "education",
         "medical", "business", "other"],
        size=n_samples,
        p=[0.30, 0.15, 0.15, 0.12, 0.10, 0.10, 0.08],
    )
    loan_amount = np.clip(rng.normal(15000, 8000, size=n_samples), 500, None).round(2)

    # --- Latent "creditworthiness" score used to generate the target ----
    # Higher score = more creditworthy. Built from a weighted combination
    # of the above features plus noise, so the relationships are learnable
    # but not perfectly deterministic (mirrors real-world data).
    z = (
        0.9 * (annual_income / annual_income.std())
        - 1.4 * (debt_to_income / (debt_to_income.std() + 1e-6))
        - 1.1 * (late_payments_last_2yrs / (late_payments_last_2yrs.std() + 1e-6))
        - 0.8 * (credit_utilization / (credit_utilization.std() + 1e-6))
        + 0.6 * (credit_history_length / (credit_history_length.std() + 1e-6))
        + 0.5 * (savings_balance / (savings_balance.std() + 1e-6))
        - 0.4 * (num_credit_inquiries / (num_credit_inquiries.std() + 1e-6))
        + 0.3 * (employment_length / (employment_length.std() + 1e-6))
        - 0.5 * (existing_loans / (existing_loans.std() + 1e-6))
        + rng.normal(0, 1.0, size=n_samples)  # noise
    )

    prob_good = 1 / (1 + np.exp(-z))  # sigmoid -> probability of being "good" credit
    creditworthy = (rng.uniform(size=n_samples) < prob_good).astype(int)  # 1 = good, 0 = bad/default risk

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "employment_length_years": employment_length,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
        "loan_amount": loan_amount,
        "existing_loans": existing_loans,
        "credit_history_length_years": credit_history_length,
        "monthly_debt": monthly_debt,
        "monthly_income": monthly_income,
        "debt_to_income_ratio": debt_to_income,
        "late_payments_last_2yrs": late_payments_last_2yrs,
        "credit_utilization": credit_utilization,
        "num_credit_inquiries": num_credit_inquiries,
        "savings_balance": savings_balance,
        "creditworthy": creditworthy,  # target: 1 = creditworthy (good), 0 = high risk (bad)
    })

    # Introduce a small amount of realistic missingness
    for col in ["employment_length_years", "savings_balance", "credit_history_length_years"]:
        mask = rng.uniform(size=n_samples) < 0.03
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_credit_dataset()
    out_path = Path(__file__).resolve().parent.parent / "data" / "credit_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(f"Target distribution:\n{df['creditworthy'].value_counts(normalize=True)}")
