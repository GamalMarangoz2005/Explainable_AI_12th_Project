import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.config import AUDIT_LOG_PATH, METADATA_PATH, PIPELINE_PATH
from src.explain import greedy_counterfactual

st.set_page_config(page_title="Credit-Risk XAI Support", layout="wide")

@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(PIPELINE_PATH)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, meta

pipeline, meta = load_artifacts()
threshold = float(meta["threshold"])
bounds = meta["numeric_bounds"]

st.warning(
    "Decision-Support Disclaimer: This output supports — but does not replace — human credit review. "
    "Explanations are approximations of model behavior, not causal proof."
)

st.title("Explainable Credit-Risk Decision Support")

# Minimal, non-sensitive input controls matching training schema
with st.form("applicant_form"):
    col1, col2, col3 = st.columns(3)
    duration = col1.slider("Duration (months)", int(bounds["duration"][0]), int(bounds["duration"][1]), 24)
    amount = col2.number_input("Credit Amount", min_value=float(bounds["credit_amount"][0]),
                               max_value=float(bounds["credit_amount"][1]), value=2500.0, step=100.0)
    age = col3.slider("Applicant Age (years)", 18, 80, 35)

    checking = st.selectbox("Checking Account Status", ["<0", "0<=X<200", ">=200", "no checking"])
    purpose = st.selectbox("Loan Purpose", ["radio/TV", "education", "furniture/equipment", "new car", "used car", "business"])
    submitted = st.form_submit_button("Evaluate Application")

if submitted:
    row = pd.Series({
        "checking_status": checking,
        "duration": duration,
        "purpose": purpose,
        "credit_amount": amount,
        "age": age,
    })
    # Align strictly with training columns (filling unexposed fields as NaN for pipeline imputation)
    aligned = pd.DataFrame([{c: row.get(c, np.nan) for c in meta["feature_columns"]}])

    prob_bad = float(pipeline.predict_proba(aligned)[:, 1][0])
    pred_label = "High Risk (Bad)" if prob_bad >= threshold else "Low Risk (Good)"
    margin = abs(prob_bad - threshold)

    st.subheader(f"Prediction: {pred_label}  |  Risk Probability: {prob_bad:.3f}")
    if margin < 0.10:
        st.error(f"Uncertainty Warning: Prediction is within {margin:.3f} of threshold ({threshold:.2f}). Escalate to manual underwriting.")

    # Local perturbation-based factor proxy (fast, deterministic for live UI)
    base_p = prob_bad
    impacts = []
    for col in ["duration", "credit_amount"]:
        if col in aligned.columns:
            perturbed = aligned.copy()
            perturbed[col] = perturbed[col] * 0.8
            p_new = float(pipeline.predict_proba(perturbed)[:, 1][0])
            impacts.append({"feature": col, "delta_risk_if_20pct_lower": round(p_new - base_p, 3)})
    imp_df = pd.DataFrame(impacts)
    st.markdown("**Supporting / Opposing Factors (20% reduction sensitivity)**")
    st.bar_chart(imp_df.set_index("feature"))

    cf = greedy_counterfactual(pipeline, aligned.iloc[0], threshold, bounds)
    st.markdown("**Feasible Counterfactual (Immutable attributes locked)**")
    st.json(cf)

    # Audit log (no raw sensitive identifiers stored)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": meta.get("model_version", "v1.0"),
        "threshold": threshold,
        "pred_class": int(prob_bad >= threshold),
        "prob_bad": round(prob_bad, 4),
    }
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")