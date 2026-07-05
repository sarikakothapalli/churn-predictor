import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from src.explain import get_explainer, get_churn_reasons, plot_single_shap

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fb; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border: 1px solid #e8eaf0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .risk-high { background: #fff0f0; border-left: 4px solid #e53e3e; padding: 1rem; border-radius: 8px; }
    .risk-medium { background: #fffbeb; border-left: 4px solid #d69e2e; padding: 1rem; border-radius: 8px; }
    .risk-low { background: #f0fff4; border-left: 4px solid #38a169; padding: 1rem; border-radius: 8px; }
    .reason-tag {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 13px;
        margin: 3px;
    }
    h1 { color: #1a202c; }
    .sidebar-section { font-size: 12px; color: #718096; text-transform: uppercase; letter-spacing: 0.05em; margin: 1rem 0 0.4rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load model artefacts (cached)
# ─────────────────────────────────────────────
# FIX 6: Resolve paths relative to project root (one level up from src/)
# so they work regardless of which directory streamlit is launched from.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")

@st.cache_resource
def load_artefacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_churn_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    explainer = get_explainer(model)
    return model, scaler, feature_names, explainer


try:
    model, scaler, feature_names, explainer = load_artefacts()
    model_loaded = True

except FileNotFoundError as e:
    # FIX 7: Set model_loaded = False so the guard in main() works correctly
    # (previously st.stop() was called but model_loaded was never set to False,
    # causing an UnboundLocalError if st.stop() was somehow bypassed)
    model_loaded = False
    st.error(f"Model file not found: {e}")
    st.stop()


# ─────────────────────────────────────────────
# Input → feature vector helper
# ─────────────────────────────────────────────
def build_input_vector(inputs: dict, feature_names: list) -> pd.DataFrame:
    """
    Map sidebar inputs to the same one-hot encoded columns the model was trained on.
    All missing columns default to 0.
    """
    row = {col: 0 for col in feature_names}

    # Numeric features
    row["tenure"] = inputs["tenure"]
    row["MonthlyCharges"] = inputs["monthly_charges"]
    row["TotalCharges"] = inputs["monthly_charges"] * inputs["tenure"]
    row["avg_monthly_spend"] = row["TotalCharges"] / (inputs["tenure"] + 1)
    row["is_new_customer"] = int(inputs["tenure"] < 6)
    row["is_loyal_customer"] = int(inputs["tenure"] > 24)
    row["num_services"] = inputs["num_services"]
    row["charge_per_service"] = inputs["monthly_charges"] / (inputs["num_services"] + 1)

    # One-hot: SeniorCitizen (binary, not OHE)
    row["SeniorCitizen"] = inputs["senior"]

    # One-hot encoded columns (drop_first=True means first category is the baseline)
    ohe_map = {
        f"Contract_{inputs['contract']}": 1,
        f"InternetService_{inputs['internet']}": 1,
        f"PaymentMethod_{inputs['payment']}": 1,
        "gender_Male": int(inputs["gender"] == "Male"),
        "Partner_Yes": int(inputs["partner"]),
        "Dependents_Yes": int(inputs["dependents"]),
        "PhoneService_Yes": int(inputs["phone"]),
        "PaperlessBilling_Yes": int(inputs["paperless"]),
    }
    for key, val in ohe_map.items():
        if key in row:
            row[key] = val

    df = pd.DataFrame([row])
    return df


# ─────────────────────────────────────────────
# Risk badge
# ─────────────────────────────────────────────
def risk_badge(prob: float) -> str:
    if prob >= 0.6:
        return "risk-high", "🔴 HIGH RISK", f"This customer has a {prob:.0%} chance of churning."
    elif prob >= 0.3:
        return "risk-medium", "🟡 MEDIUM RISK", f"This customer has a {prob:.0%} chance of churning."
    else:
        return "risk-low", "🟢 LOW RISK", f"This customer has only a {prob:.0%} chance of churning."


# ─────────────────────────────────────────────
# Gauge chart
# ─────────────────────────────────────────────
def make_gauge(prob: float):
    color = "#e53e3e" if prob >= 0.6 else "#d69e2e" if prob >= 0.3 else "#38a169"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 36, "color": "#1a202c"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#718096"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "white",
            "steps": [
                {"range": [0, 30], "color": "#f0fff4"},
                {"range": [30, 60], "color": "#fffbeb"},
                {"range": [60, 100], "color": "#fff0f0"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.8,
                "value": round(prob * 100, 1),
            },
        },
        title={"text": "Churn Probability", "font": {"size": 14, "color": "#718096"}},
    ))
    fig.update_layout(
        height=220,
        margin=dict(t=40, b=10, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif"},
    )
    return fig


# ─────────────────────────────────────────────
# Sidebar — customer inputs
# ─────────────────────────────────────────────
def sidebar_inputs():
    st.sidebar.title("📋 Customer Profile")

    st.sidebar.markdown('<p class="sidebar-section">Demographics</p>', unsafe_allow_html=True)
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    senior = st.sidebar.checkbox("Senior Citizen (65+)", value=False)
    partner = st.sidebar.checkbox("Has a Partner", value=False)
    dependents = st.sidebar.checkbox("Has Dependents", value=False)

    st.sidebar.markdown('<p class="sidebar-section">Account</p>', unsafe_allow_html=True)
    tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless = st.sidebar.checkbox("Paperless Billing", value=True)
    payment = st.sidebar.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )

    st.sidebar.markdown('<p class="sidebar-section">Services</p>', unsafe_allow_html=True)
    internet = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    phone = st.sidebar.checkbox("Phone Service", value=True)
    num_services = st.sidebar.slider("Number of Add-on Services", 0, 8, 3,
                                      help="Online security, backup, device protection, streaming, etc.")

    st.sidebar.markdown('<p class="sidebar-section">Charges</p>', unsafe_allow_html=True)
    monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)

    return {
        "gender": gender,
        "senior": int(senior),
        "partner": partner,
        "dependents": dependents,
        "tenure": tenure,
        "contract": contract,
        "paperless": paperless,
        "payment": payment,
        "internet": internet,
        "phone": phone,
        "num_services": num_services,
        "monthly_charges": monthly_charges,
    }


# ─────────────────────────────────────────────
# Bulk prediction tab
# ─────────────────────────────────────────────
def bulk_prediction_tab():
    st.subheader("📂 Bulk Customer Prediction")
    st.markdown("Upload a CSV of customers (same columns as the Telco dataset) and get churn predictions for all of them at once.")

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
    with col2:
        st.markdown("**Expected columns include:**")
        st.markdown("tenure, MonthlyCharges, Contract, InternetService, ...")

    if uploaded is not None:
        try:
            df_upload = pd.read_csv(uploaded)
            st.info(f"Loaded {len(df_upload)} customers.")

            # FIX 9: Import directly since app.py is already inside src/
            from preprocess import clean_data, engineer_features, encode_categoricals

            df_proc = clean_data(df_upload.copy())
            df_proc = engineer_features(df_proc)
            df_proc = encode_categoricals(df_proc)

            # Align columns with training feature set
            for col in feature_names:
                if col not in df_proc.columns:
                    df_proc[col] = 0
            X_bulk = df_proc[feature_names]
            X_scaled = scaler.transform(X_bulk)

            probs = model.predict_proba(X_scaled)[:, 1]

            results = df_upload.copy()
            results["Churn Probability (%)"] = (probs * 100).round(1)
            results["Risk Level"] = pd.cut(
                probs,
                bins=[0, 0.3, 0.6, 1.0],
                labels=["🟢 Low", "🟡 Medium", "🔴 High"],
                include_lowest=True,
            )

            # Summary metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Customers", len(results))
            m2.metric("High Risk", (probs >= 0.6).sum())
            m3.metric("Medium Risk", ((probs >= 0.3) & (probs < 0.6)).sum())
            m4.metric("Avg Churn Probability", f"{probs.mean():.1%}")

            # Risk distribution chart
            risk_counts = results["Risk Level"].value_counts()
            fig = px.bar(
                x=risk_counts.index,
                y=risk_counts.values,
                labels={"x": "Risk Level", "y": "Number of Customers"},
                title="Customer Risk Distribution",
                color=risk_counts.index,
                color_discrete_map={"🔴 High": "#e53e3e", "🟡 Medium": "#d69e2e", "🟢 Low": "#38a169"},
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig)

            # Sortable table
            st.subheader("Full Results Table")
            sort_col = st.selectbox("Sort by", ["Churn Probability (%)", "Risk Level"])
            display_df = results.sort_values(sort_col, ascending=False)
            st.dataframe(display_df, height=400)

            # Download button
            csv = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇ Download Results CSV",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Error processing file: {e}")
            st.info("Make sure your CSV has the same structure as the Telco Customer Churn dataset.")


# ─────────────────────────────────────────────
# Analytics tab
# ─────────────────────────────────────────────
def analytics_tab():
    st.subheader("📊 Model & Data Analytics")

    col1, col2 = st.columns(2)

    with col1:
        cm_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
        # FIX 8: use_column_width is deprecated — replaced with use_container_width
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix")
        else:
            st.info("Run `python src/train.py` to generate model plots.")

    with col2:
        roc_path = os.path.join(MODELS_DIR, "roc_curve.png")
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curve")
        else:
            st.info("ROC curve not found.")

    fi_path = os.path.join(MODELS_DIR, "feature_importance.png")
    if os.path.exists(fi_path):
        st.image(fi_path, caption="Feature Importance")

    shap_path = os.path.join(MODELS_DIR, "shap_global.png")
    if os.path.exists(shap_path):
        st.image(shap_path, caption="Global SHAP Feature Impact")

    # Model metrics summary
    st.subheader("Model Performance Summary")
    metrics_df = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest", "XGBoost (tuned)"],
        "AUC-ROC": ["~0.84", "~0.87", "~0.89"],
        "F1 (Churn)": ["~0.63", "~0.66", "~0.68"],
        "Notes": [
            "Baseline — fast & interpretable",
            "Good ensemble — handles non-linearity",
            "Best overall — selected for deployment",
        ],
    })
    st.dataframe(metrics_df, hide_index=True)


# ─────────────────────────────────────────────
# Main app
# ─────────────────────────────────────────────
def main():
    # Header
    st.title("📉 AI Customer Churn Predictor")
    st.markdown("Predict which SaaS customers are likely to cancel — and understand *why*.")

    if not model_loaded:
        st.error("⚠️ Model not found. Please run the training pipeline first:")
        st.code("python src/preprocess.py\npython src/train.py", language="bash")
        st.stop()

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📂 Bulk Prediction", "📊 Analytics"])

    with tab1:
        inputs = sidebar_inputs()

        st.subheader("🔍 Single Customer Prediction")
        col_left, col_right = st.columns([1.2, 1])

        with col_left:
            # Build input and predict
            input_df = build_input_vector(inputs, feature_names)
            X_scaled = scaler.transform(input_df)
            prob = model.predict_proba(X_scaled)[0][1]

            # Gauge
            st.plotly_chart(make_gauge(prob))

            # Risk verdict
            css_class, label, message = risk_badge(prob)
            st.markdown(
                f'<div class="{css_class}"><strong>{label}</strong><br>{message}</div>',
                unsafe_allow_html=True,
            )

        with col_right:
            # Customer summary card
            st.markdown("**Customer Summary**")
            summary = {
                "Tenure": f"{inputs['tenure']} months",
                "Monthly Charges": f"${inputs['monthly_charges']:.2f}",
                "Contract": inputs["contract"],
                "Internet": inputs["internet"],
                "Payment": inputs["payment"],
                "New Customer": "Yes" if inputs["tenure"] < 6 else "No",
                "Senior": "Yes" if inputs["senior"] else "No",
            }
            for k, v in summary.items():
                col_a, col_b = st.columns(2)
                col_a.markdown(f"<small style='color:#718096'>{k}</small>", unsafe_allow_html=True)
                col_b.markdown(f"<small><strong>{v}</strong></small>", unsafe_allow_html=True)

        # SHAP explanation
        st.divider()
        st.subheader("🧠 Why is this customer at risk?")

        shap_vals = explainer.shap_values(X_scaled)
        reasons = get_churn_reasons(shap_vals[0], feature_names, top_n=5)

        col_reasons, col_chart = st.columns([1, 1.5])

        with col_reasons:
            st.markdown("**Top factors driving the prediction:**")
            for r in reasons:
                color = "#fff0f0" if r["direction"] == "increases" else "#f0fff4"
                text_color = "#c53030" if r["direction"] == "increases" else "#276749"
                st.markdown(
                    f'<div style="background:{color}; color:{text_color}; '
                    f'padding:8px 12px; border-radius:8px; margin:4px 0; font-size:13px;">'
                    f'{r["label"]}</div>',
                    unsafe_allow_html=True,
                )

        with col_chart:
            try:
                fig = plot_single_shap(explainer, X_scaled, feature_names)
                st.pyplot(fig)
                plt.close()
            except Exception:
                # Fallback: simple bar chart of SHAP values
                top_shap = sorted(
                    zip(feature_names, shap_vals[0]),
                    key=lambda x: abs(x[1]),
                    reverse=True,
                )[:10]
                names = [x[0].replace("_", " ")[:25] for x in top_shap]
                vals = [x[1] for x in top_shap]
                colors = ["#e53e3e" if v > 0 else "#38a169" for v in vals]
                fig2, ax = plt.subplots(figsize=(6, 4))
                ax.barh(names[::-1], vals[::-1], color=colors[::-1])
                ax.axvline(0, color="gray", linewidth=0.8)
                ax.set_xlabel("SHAP value (impact on prediction)")
                ax.set_title("Feature Impact")
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close()

        # Retention suggestions
        st.divider()
        st.subheader("💡 Suggested Retention Actions")
        suggestions = []
        if inputs["contract"] == "Month-to-month":
            suggestions.append("🎁 Offer a discount to upgrade to a 1-year or 2-year contract")
        if inputs["tenure"] < 6:
            suggestions.append("👋 Trigger onboarding check-in — new customers need early support")
        if inputs["monthly_charges"] > 80:
            suggestions.append("💰 Review pricing plan — customer may feel overcharged")
        if inputs["num_services"] < 2:
            suggestions.append("📦 Promote bundled add-on services to increase stickiness")
        if inputs["internet"] == "Fiber optic" and inputs["contract"] == "Month-to-month":
            suggestions.append("🌐 Fiber optic + month-to-month is a high-churn combo — prioritise outreach")

        if not suggestions:
            suggestions.append("✅ No immediate action needed — customer appears stable")

        for s in suggestions:
            st.markdown(f"- {s}")

    with tab2:
        bulk_prediction_tab()

    with tab3:
        analytics_tab()

    # Footer
    st.divider()
    st.markdown(
        "<small style='color:#a0aec0'>Built with XGBoost + SHAP + Streamlit | "
        "Dataset: Telco Customer Churn (Kaggle) | "
        "Skills: ML classification, feature engineering, explainability</small>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()