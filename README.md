# Credit Scoring Model

Predicts an individual's **creditworthiness** using financial history, via
classic classification algorithms — Logistic Regression, Decision Tree, and
Random Forest — with full evaluation and model comparison.

## Project Structure

```
credit_scoring_project/
├── data/
│   └── credit_data.csv              # generated synthetic dataset (5,000 records)
├── src/
│   ├── generate_data.py             # synthetic dataset generator
│   ├── feature_engineering.py       # cleaning + feature engineering
│   ├── train_model.py               # trains & evaluates all 3 models
│   └── predict.py                   # scores new applicants with the best model
├── models/
│   ├── best_credit_model.pkl        # best-performing pipeline (auto-selected by ROC-AUC)
│   ├── all_models.pkl               # all three trained pipelines
│   └── best_model_info.json         # which model won + its metrics
├── outputs/
│   ├── model_comparison.csv         # Accuracy / Precision / Recall / F1 / ROC-AUC table
│   ├── classification_reports.json  # full sklearn reports per model
│   ├── roc_curve_comparison.png     # ROC curves, all models overlaid
│   ├── confusion_matrix_*.png       # confusion matrix per model
│   ├── feature_importance_random_forest.csv
│   └── feature_importance_random_forest.png
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Generate the synthetic dataset
python src/generate_data.py

# 2. Train & evaluate all three models
python src/train_model.py

# 3. Score new applicants with the best model
python src/predict.py
```

## Dataset

Since real credit-bureau data is sensitive/restricted, `generate_data.py`
creates a **synthetic dataset (5,000 records)** with realistic relationships
between features and default risk — structured like real-world datasets
(e.g. German Credit / "Give Me Some Credit"). Feel free to swap in your own
CSV as long as it has the same columns (see `feature_engineering.py`).

**Raw fields included:**
`age, annual_income, employment_length_years, home_ownership, loan_purpose,
loan_amount, existing_loans, credit_history_length_years, monthly_debt,
monthly_income, debt_to_income_ratio, late_payments_last_2yrs,
credit_utilization, num_credit_inquiries, savings_balance, creditworthy (target)`

## Feature Engineering

`feature_engineering.py` adds:
- Median imputation for missing values
- Recomputed **debt-to-income ratio** (safe against divide-by-zero)
- **loan_to_income_ratio**, **savings_to_income_ratio**
- Binary flags: `is_long_credit_history`, `high_utilization`, `has_late_payments`
- `risk_flag_count` — a rule-based composite risk indicator combining 5 risky-behavior signals

Categorical features (`home_ownership`, `loan_purpose`) are one-hot encoded;
numeric features are standardized — both inside an sklearn `Pipeline` so
preprocessing is never leaked between train/test splits.

## Models Trained

| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear model, `max_iter=1000` |
| Decision Tree | `max_depth=6`, `min_samples_leaf=20` to limit overfitting |
| Random Forest | `n_estimators=300`, `max_depth=10`, `min_samples_leaf=10` |

All three share the same preprocessing pipeline and train/test split
(80/20, stratified by target) for a fair comparison.

## Evaluation Metrics

Each model is scored on the held-out test set with:
- **Accuracy**
- **Precision** — of predicted "creditworthy", how many actually are
- **Recall** — of actual "creditworthy" applicants, how many were caught
- **F1-Score** — harmonic mean of precision & recall
- **ROC-AUC** — ranking quality across all thresholds (most robust metric here, since the target is imbalanced ~18% creditworthy / 82% high-risk in the synthetic data)

The model with the **highest ROC-AUC** is automatically selected and saved
as `models/best_credit_model.pkl`.

## Scoring New Applicants

`predict.py` loads the saved pipeline and outputs, for each applicant:
- `predicted_creditworthy` (0/1)
- `creditworthiness_score` — 0-100 style score (predicted probability × 100)
- `risk_tier` — High Risk / Elevated Risk / Moderate Risk / Low Risk

Edit the `DEMO_APPLICANTS` DataFrame in `predict.py` (or load your own CSV)
to score real applicants.

## Notes / Next Steps

- The dataset is synthetic — for production use, retrain on real, properly
  licensed credit-bureau or loan-performance data.
- Since default/good-credit classes are imbalanced, consider `class_weight="balanced"`
  or resampling (SMOTE) if recall on the minority class needs to improve further.
- For deployment, wrap `predict.py`'s `score_applicants()` function in a
  REST API (e.g. FastAPI/Flask) and validate/sanitize all input fields.
