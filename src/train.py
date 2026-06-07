"""
train.py
--------
Trains Logistic Regression, Random Forest, and XGBoost on the
processed churn dataset. Applies SMOTE to handle class imbalance,
evaluates all models, tunes the best one with GridSearchCV, and
saves the final model + scaler to /models.

Usage:
    python src/train.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    RocCurveDisplay,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROCESSED_PATH = "data/processed/clean_churn.csv"
MODELS_DIR = "models"
RANDOM_STATE = 42

# FIX 4: Removed stray module-level df["charge_per_service"] and df["is_loyal_customer"]
# assignments that caused NameError on import. These features are computed
# inside engineer_features() in preprocess.py — they don't belong here.

# ─────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────
def load_processed_data():
    df = pd.read_csv(PROCESSED_PATH)
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    print(f"[train] Loaded processed data: {X.shape[0]} rows, {X.shape[1]} features.")
    print(f"[train] Churn rate: {y.mean():.1%}")
    return X, y


# ─────────────────────────────────────────────
# 2. Split + balance + scale
# ─────────────────────────────────────────────
def prepare_splits(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[train] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # SMOTE to balance training set only
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print(f"[train] After SMOTE: {X_train_bal.shape[0]} training samples "
          f"(churn rate: {y_train_bal.mean():.1%})")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(X.columns.tolist(), f"{MODELS_DIR}/feature_names.pkl")
    print(f"[train] Scaler saved → {MODELS_DIR}/scaler.pkl")

    return X_train_scaled, X_test_scaled, y_train_bal, y_test, scaler


# ─────────────────────────────────────────────
# 3. Baseline model comparison
# ─────────────────────────────────────────────
def train_baseline_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
    }

    results = {}
    print("\n" + "=" * 55)
    print("BASELINE MODEL COMPARISON")
    print("=" * 55)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)

        report = classification_report(y_test, y_pred, output_dict=True)
        f1_churn = report["1"]["f1-score"]
        precision_churn = report["1"]["precision"]
        recall_churn = report["1"]["recall"]

        results[name] = {
            "model": model,
            "auc": auc,
            "f1": f1_churn,
            "precision": precision_churn,
            "recall": recall_churn,
        }

        print(f"\n{name}")
        print(f"  AUC-ROC  : {auc:.4f}")
        print(f"  F1 (churn): {f1_churn:.4f}")
        print(f"  Precision : {precision_churn:.4f}")
        print(f"  Recall    : {recall_churn:.4f}")

    print("\n" + "=" * 55)
    return results


# ─────────────────────────────────────────────
# 4. Hyperparameter tuning on XGBoost
# ─────────────────────────────────────────────
def tune_xgboost(X_train, y_train):
    print("\n[train] Tuning XGBoost with GridSearchCV (cv=5)...")

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    xgb = XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        verbosity=0,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        xgb, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1
    )
    gs.fit(X_train, y_train)

    print(f"\n[train] Best params: {gs.best_params_}")
    print(f"[train] Best CV AUC : {gs.best_score_:.4f}")
    return gs.best_estimator_


# ─────────────────────────────────────────────
# 5. Evaluate final model
# ─────────────────────────────────────────────
def evaluate_final_model(model, X_test, y_test, feature_names):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 55)
    print("FINAL MODEL EVALUATION")
    print("=" * 55)
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"AUC-ROC: {roc_auc_score(y_test, y_prob):.4f}")

    # Confusion matrix plot
    os.makedirs("models", exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"], ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Final XGBoost Model")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=120)
    print("[train] Confusion matrix saved → models/confusion_matrix.png")
    plt.close()

    # ROC curve plot
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name="XGBoost")
    ax.set_title("ROC Curve — Final XGBoost Model")
    plt.tight_layout()
    plt.savefig("models/roc_curve.png", dpi=120)
    print("[train] ROC curve saved → models/roc_curve.png")
    plt.close()

    # Feature importance (top 15)
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)[:15]
    fig, ax = plt.subplots(figsize=(7, 5))
    feat_imp.sort_values().plot(kind="barh", ax=ax, color="#1D9E75")
    ax.set_title("Top 15 Feature Importances (XGBoost)")
    ax.set_xlabel("Importance score")
    plt.tight_layout()
    plt.savefig("models/feature_importance.png", dpi=120)
    print("[train] Feature importance chart saved → models/feature_importance.png")
    plt.close()


# ─────────────────────────────────────────────
# 6. Save final model
# ─────────────────────────────────────────────
def save_model(model):
    path = f"{MODELS_DIR}/best_churn_model.pkl"
    joblib.dump(model, path)
    print(f"\n[train] Final model saved → {path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def run_training():
    X, y = load_processed_data()
    X_train, X_test, y_train, y_test, scaler = prepare_splits(X, y)
    feature_names = X.columns.tolist()

    results = train_baseline_models(X_train, X_test, y_train, y_test)

    best_model = tune_xgboost(X_train, y_train)
    evaluate_final_model(best_model, X_test, y_test, feature_names)
    save_model(best_model)

    print("\n[train] ✓ Training complete!")


if __name__ == "__main__":
    run_training()