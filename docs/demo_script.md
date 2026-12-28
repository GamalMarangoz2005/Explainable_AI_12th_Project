# 5-Minute Live Demonstration Script

**Project:** Explainable and Responsible Credit-Risk Decision Support System  
**Presenter:** Gamal Moustafa El-Marangoz  
**Total Runtime:** $\le 5$ minutes  
**Repository:** `https://github.com/GamalMarangoz2005/credit-risk-xai`

---

## Pre-Demo Checklist (30 seconds before recording)
1. Activate the virtual environment (`source .venv/bin/activate`).
2. Keep VS Code / Jupyter open to `notebooks/credit_risk_xai.ipynb` with all outputs rendered.
3. Have `streamlit run app/streamlit_app.py` running in a terminal tab and `http://localhost:8501` open in the browser.
4. Keep `artifacts/audit_log.jsonl` open or ready to inspect via `tail -n 5 artifacts/audit_log.jsonl`.

---

## 0:00 – 0:45 | Problem & Leakage-Safe Lifecycle
* **Show:** `src/pipeline.py` and **Cell 2** of `notebooks/credit_risk_xai.ipynb`.
* **Say:**
  * *"This system predicts whether a loan applicant represents a good (`0`) or bad (`1`) credit risk using the UCI Statlog German Credit dataset."*
  * *"Before any EDA, imputation, scaling, encoding, or tuning, I isolated a stratified 20% test set (`n = 200`, 30% bad-credit rate). All preprocessing lives inside a single scikit-learn `Pipeline` fitted strictly inside each cross-validation fold."*

---

## 0:45 – 2:00 | Model Comparison & Global / Local Explainability
* **Show:** **Cells 4, 6, and 8** (CV table, SHAP summary plot, PDP plots, and the four local test cases).
* **Say:**
  * *"On 5-fold stratified CV, Logistic Regression achieved ROC-AUC `0.769 ± 0.053`, while the complex model achieved `0.782 ± 0.044` with lower variance. I froze the OOF decision threshold at `0.28` (balanced accuracy `0.721`) before opening the test set."*
  * *"Permutation importance and SHAP show `credit_amount`, `checking_status`, and `duration` are the top drivers—for example, longer durations and low checking balances push risk upward."*
  * *"I also analyzed four required test cases (`TN`, `TP`, `FP`, `FN`) and generated counterfactuals showing the smallest feasible changes while locking immutable attributes."*

---

## 2:00 – 3:00 | Fairness Audit & Mitigation
* **Show:** **Cell 9** (fairness tables before and after mitigation).
* **Say:**
  * *"I evaluated bias across `age_group` and `sex_proxy`. Before mitigation, `age_group` had a demographic parity difference of `0.223` and an equal-opportunity difference of `0.150`."*
  * *"Applying per-group thresholds tuned only on the development OOF predictions reduced the age DP gap to `0.049` and EO gap to `0.027` (balanced accuracy `0.679`), and reduced the `sex_proxy` DP gap from `0.140` to `0.007` (balanced accuracy `0.711`)."*
  * *"This highlights the real performance–fairness trade-off—and no single metric guarantees fairness."*

---

## 3:00 – 3:45 | Concept Drift & Monitoring Plan
* **Show:** **Cell 10** (drift output).
* **Say:**
  * *"To test production readiness, I simulated a macro-economic shift (`duration × 1.35`, `credit_amount × 1.25`). `duration` triggered a `RETRAIN_ALERT` (`PSI = 0.6646`, `KS = 0.3525`), `credit_amount` triggered a `WARN` (`PSI = 0.2140`), and mean predicted risk rose from `0.345` to `0.398`."*
  * *"In production, `PSI ≥ 0.25` triggers human review and retraining on newly labeled data."*

---

## 3:45 – 5:00 | Deployed Streamlit App & Audit Log
* **Show:** Browser at `http://localhost:8501`, submit a borderline applicant, then show the terminal output of `tail -n 1 artifacts/audit_log.jsonl`.
* **Say:**
  * *"Finally, the Streamlit app loads the exact frozen pipeline and metadata without retraining."*
  * *"It validates input ranges, displays the risk category and probability, warns when a prediction is close to the `0.28` threshold, plots local factor sensitivities, suggests a feasible counterfactual, and displays a human-oversight disclaimer."*
  * *"Each evaluation appends only timestamp, model version, threshold, predicted class, and probability to `artifacts/audit_log.jsonl`—keeping sensitive personal data out of the logs."*