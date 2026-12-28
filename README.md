# Explainable and Responsible Credit-Risk Decision Support System

A leakage-safe, explainable machine-learning system for credit-risk assessment built on the **UCI Statlog German Credit Data** (`credit-g` via OpenML).

It separates an untouched 20% stratified test set **before** any preprocessing or tuning, compares an interpretable baseline (**Logistic Regression**) against a complex model (**LightGBM** with Random Forest fallback), generates global/local/counterfactual explanations, audits group fairness with mitigation, simulates concept drift (**PSI / KS**), and serves predictions through a **Streamlit** web app using a single saved pipeline.

---

## Key Features
* **Strict Leakage-Safe Lifecycle:** 80/20 stratified split (`random_state=42`) before EDA, preprocessing, tuning, or model selection.
* **Fold-Scoped Pipeline:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` fitted strictly inside each cross-validation fold.
* **Explainability (XAI):** Permutation importance, SHAP summary plots, Partial Dependence Plots (PDP), four required local test cases (`TN`, `TP`, `FP`, `FN`), and feasible counterfactuals.
* **Fairness & Mitigation:** Group-fairness audit across `age_group` and `sex_proxy` (demographic parity & equal opportunity) with dev-tuned per-group threshold mitigation.
* **Drift Monitoring:** Macro-shock simulation using Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests with automated `OK / WARN / RETRAIN_ALERT` thresholds.
* **Production-Style App:** Streamlit interface loading the frozen `artifacts/credit_risk_pipeline.joblib` without retraining, complete with uncertainty warnings, human-oversight disclaimer, and audit logging.

---

## Project Structure

```text
credit-risk-xai/
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/
│   ├── credit_risk_pipeline.joblib   # Frozen preprocessing + trained model
│   ├── metadata.json                 # Threshold, version, schema, numeric bounds
│   └── audit_log.jsonl               # Created at runtime by Streamlit app
├── notebooks/
│   └── credit_risk_xai.ipynb         # Full reproducible analysis (Cells 1–10)
├── src/
│   ├── __init__.py
│   ├── config.py                     # Seed, paths, immutable & sensitive columns
│   ├── data.py                       # Dataset loader & fairness audit slicing
│   ├── pipeline.py                   # ColumnTransformer + model builders
│   ├── explain.py                    # 4-case selector & greedy counterfactuals
│   ├── fairness.py                   # Group metrics & threshold mitigation
│   └── drift.py                      # PSI & KS drift reporting
├── app/
│   └── streamlit_app.py              # Deployed decision-support UI
└── docs/
    ├── technical_report.md           # Full methodology, results & limitations
    ├── MODEL_CARD.md                 # Model card & intended-use statement
    └── demo_script.md                # 5-minute walkthrough script