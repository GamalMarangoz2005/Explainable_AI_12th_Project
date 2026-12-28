Here is an enhanced, copy-ready `README.md` that walks anyone from cloning the repository to running the notebook and launching the Streamlit app smoothly, with clear troubleshooting notes for the exact gotchas you hit (Python/SHAP/PDP).

```markdown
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

```

---

## Prerequisites

* **Python 3.10–3.12** recommended (Python 3.13/3.14 can work, though prebuilt wheels for `shap` / `lightgbm` are smoothest on 3.11–3.12).
* **Git** and an active internet connection (only required on the first notebook run to fetch `credit-g` from OpenML).

---

## Quick Start (Recommended)

### 1. Clone the repository

```bash
git clone [https://github.com/GamalMarangoz2005/credit-risk-xai.git](https://github.com/GamalMarangoz2005/credit-risk-xai.git)
cd credit-risk-xai

```

### 2. Create and activate a virtual environment

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate

```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt

```

### 4. Launch the Streamlit App (uses pre-saved artifacts)

If `artifacts/credit_risk_pipeline.joblib` and `artifacts/metadata.json` are already present, you can run the app immediately without retraining:

```bash
streamlit run app/streamlit_app.py

```

Open **`http://localhost:8501`** in your browser.

---

## Reproducing the Analysis (Notebook)

To re-run the entire leakage-safe pipeline, regenerate plots/tables, and overwrite the saved artifacts:

```bash
jupyter notebook notebooks/credit_risk_xai.ipynb

```

1. Select the `.venv` Python kernel in Jupyter / VS Code.
2. Run **Cells 1–10** sequentially from a fresh kernel (`random_state=42`).
3. Verify that `artifacts/credit_risk_pipeline.joblib` and `artifacts/metadata.json` are updated.

> **Tip:** To avoid the harmless `TqdmWarning: IProgress not found` message when running `shap` in notebooks, run:

bash
 ```
> pip install -U ipywidgets jupyter
> 
> 
```

---

## Troubleshooting

* **`ModuleNotFoundError: No module named 'src'`:** Make sure you launch `streamlit` from the repository root (`credit-risk-xai/`), or keep `sys.path.insert(0, str(Path.cwd().parent))` in Cell 1 when running the notebook from `notebooks/`.
* **`ValueError: The column ... contains integer data` in PDP:** Scikit-learn requires float-typed numeric columns for `PartialDependenceDisplay.from_estimator`. Cell 6 casts a local plotting copy to `float` without altering the fitted pipeline.
* **Notebook cell stuck spinning on first import:** Restart the Jupyter kernel and check the **Jupyter** output panel; `shap` / `numba` can take extra time on first import.
* **`artifacts/audit_log.jsonl`:** Created automatically when you submit an applicant in the Streamlit UI. It logs only `timestamp_utc`, `model_version`, `threshold`, `pred_class`, and `prob_bad` (no raw sensitive identifiers) and is excluded by `.gitignore`.

---

## Deliverables & Documentation

* **Technical Report:** [`docs/technical_report.md`](https://www.google.com/search?q=docs/technical_report.md)
* **Model Card:** [`docs/MODEL_CARD.md`](https://www.google.com/search?q=docs/MODEL_CARD.md)
* **Demo Script:** [`docs/demo_script.md`](https://www.google.com/search?q=docs/demo_script.md)

---

## Responsible-Use Disclaimer

This project is an **educational decision-support prototype**. Model outputs support—but do **not** replace—human credit underwriting. Explanations (SHAP, permutation importance, PDP, and counterfactuals) approximate model behavior and are **not** proof of causality. Fairness metrics are reported honestly as diagnostics, not guarantees of fairness.



To update your GitHub repo with the new README:

bash

```
git add README.md
git commit -m "Enhance README with setup, run, and troubleshooting instructions"
git push

```