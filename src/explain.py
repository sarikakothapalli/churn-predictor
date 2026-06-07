"""
explain.py
----------
SHAP-based explainability utilities.
Used by both the Streamlit dashboard and standalone analysis.

Usage (standalone):
    python src/explain.py
"""

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODELS_DIR = "models"


def load_model_and_scaler():
    model = joblib.load(f"{MODELS_DIR}/best_churn_model.pkl")
    scaler = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    feature_names = joblib.load(f"{MODELS_DIR}/feature_names.pkl")
    return model, scaler, feature_names


def get_explainer(model):
    """Return a cached SHAP TreeExplainer for the XGBoost model."""
    return shap.TreeExplainer(model)


def get_shap_values(explainer, X_scaled: np.ndarray):
    """Compute SHAP values for a scaled feature array."""
    return explainer.shap_values(X_scaled)


def get_churn_reasons(shap_vals: np.ndarray, feature_names: list, top_n: int = 5) -> list:
    """
    Convert SHAP values for a single prediction into
    human-readable churn risk reasons.

    Returns a list of dicts: {feature, shap_value, direction, label}
    """
    indices = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    reasons = []
    for i in indices:
        val = shap_vals[i]
        name = feature_names[i]
        # Make feature names more readable
        readable = name.replace("_", " ").replace("Yes", "").strip()
        if val > 0:
            direction = "increases"
            emoji = "⬆"
        else:
            direction = "decreases"
            emoji = "⬇"
        reasons.append({
            "feature": readable,
            "raw_feature": name,
            "shap_value": float(val),
            "direction": direction,
            "emoji": emoji,
            "label": f"{emoji} {readable} {direction} churn risk",
        })
    return reasons


def plot_global_shap(model, X_scaled: np.ndarray, feature_names: list, save_path: str = None):
    """
    Plot a global SHAP summary bar chart (top 15 features).
    If save_path is given, saves to file; otherwise returns the Figure.
    """
    explainer = get_explainer(model)
    shap_values = get_shap_values(explainer, X_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(
        shap_values, X_scaled,
        feature_names=feature_names,
        plot_type="bar",
        max_display=15,
        show=False,
    )
    plt.title("Global Feature Impact on Churn Prediction", fontsize=13)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[explain] Global SHAP plot saved → {save_path}")
        plt.close()
    else:
        return fig


def plot_single_shap(explainer, X_single: np.ndarray, feature_names: list):
    """
    Return a matplotlib Figure with a waterfall plot for one customer.
    X_single should be shape (1, n_features).
    """
    explanation = explainer(X_single)
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.waterfall_plot(explanation[0], show=False)
    plt.title("Why is this customer at risk?", fontsize=12)
    plt.tight_layout()
    return fig


def plot_beeswarm(model, X_scaled: np.ndarray, feature_names: list):
    """
    Return a matplotlib Figure with a SHAP beeswarm plot.
    """
    explainer = get_explainer(model)
    shap_values = explainer(X_scaled[:200])  # sample for speed
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(shap_values, X_scaled[:200], feature_names=feature_names, show=False)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# Standalone run: generate & save SHAP plots
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import os
    from sklearn.preprocessing import StandardScaler

    print("[explain] Loading model, scaler, and test data...")
    model, scaler, feature_names = load_model_and_scaler()

    df = pd.read_csv("data/processed/clean_churn.csv")
    X = df.drop("Churn", axis=1)
    X_scaled = scaler.transform(X)

    os.makedirs("models", exist_ok=True)
    plot_global_shap(model, X_scaled, feature_names, save_path="models/shap_global.png")
    print("[explain] Done.")
