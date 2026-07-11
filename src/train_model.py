"""
train_model.py
----------------
Trains and evaluates three classification models for credit scoring:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest

Evaluates each using Accuracy, Precision, Recall, F1-Score, and ROC-AUC,
saves a comparison table, ROC curve plot, confusion matrices, and the
best model (pickled) to the outputs/ and models/ directories.

Run:
    python src/train_model.py
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from feature_engineering import engineer_features, get_feature_lists
from generate_data import generate_credit_dataset

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "credit_data.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    print("No dataset found — generating synthetic data...")
    df = generate_credit_dataset()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def build_preprocessor(numeric_features, categorical_features):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def evaluate_model(name, pipeline, X_test, y_test, results, roc_ax):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(auc, 4),
    })

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["High Risk", "Creditworthy"], ax=ax, cmap="Blues"
    )
    ax.set_title(f"Confusion Matrix — {name}")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / f"confusion_matrix_{name.replace(' ', '_').lower()}.png", dpi=150)
    plt.close(fig)

    # Add to shared ROC plot
    RocCurveDisplay.from_predictions(y_test, y_proba, name=f"{name} (AUC={auc:.3f})", ax=roc_ax)

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["High Risk", "Creditworthy"]))

    return classification_report(y_test, y_pred, target_names=["High Risk", "Creditworthy"], output_dict=True)


def main():
    print("Loading data...")
    df = load_data()

    print("Engineering features...")
    df = engineer_features(df)
    numeric_features, categorical_features, target = get_feature_lists()

    X = df[numeric_features + categorical_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    models = get_models()

    results = []
    reports = {}
    fig, roc_ax = plt.subplots(figsize=(6, 6))
    roc_ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")

    fitted_pipelines = {}

    for name, model in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        reports[name] = evaluate_model(name, pipeline, X_test, y_test, results, roc_ax)

    roc_ax.set_title("ROC Curve Comparison")
    roc_ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "roc_curve_comparison.png", dpi=150)
    plt.close(fig)

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    print("\n\n===== MODEL COMPARISON =====")
    print(results_df.to_string(index=False))

    results_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)
    with open(OUTPUTS_DIR / "classification_reports.json", "w") as f:
        json.dump(reports, f, indent=2)

    # --- Feature importance for Random Forest (most interpretable of the ensembles) ---
    rf_pipeline = fitted_pipelines["Random Forest"]
    ohe = rf_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(categorical_features))
    all_feature_names = numeric_features + cat_names
    importances = rf_pipeline.named_steps["classifier"].feature_importances_

    fi_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(OUTPUTS_DIR / "feature_importance_random_forest.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    top_fi = fi_df.head(15).iloc[::-1]
    ax.barh(top_fi["feature"], top_fi["importance"], color="#c96f3c")
    ax.set_title("Top 15 Feature Importances — Random Forest")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_importance_random_forest.png", dpi=150)
    plt.close(fig)

    # --- Save best model (by ROC-AUC) -------------------------------------
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    joblib.dump(best_pipeline, MODELS_DIR / "best_credit_model.pkl")
    joblib.dump(fitted_pipelines, MODELS_DIR / "all_models.pkl")

    with open(MODELS_DIR / "best_model_info.json", "w") as f:
        json.dump({
            "best_model": best_model_name,
            "metrics": results_df.iloc[0].to_dict(),
        }, f, indent=2)

    print(f"\nBest model: {best_model_name} (saved to models/best_credit_model.pkl)")
    print("All outputs saved to outputs/ directory.")


if __name__ == "__main__":
    main()
