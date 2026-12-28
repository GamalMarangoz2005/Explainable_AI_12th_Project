# Explainable and Responsible Credit-Risk Decision Support System

**Author:** Gamal Moustafa El-Marangoz  
**Registration Number** 231010989
**Course:** Explainable AI (Undergraduate Project)  
**Dataset:** UCI Statlog German Credit Data (`credit-g` via OpenML)  
**Repository:** https://github.com/GamalMarangoz2005/credit-risk-xai

---

## 1. Problem Formulation and Data Understanding

### 1.1 Prediction Objective and Intended Use
This system predicts whether a loan applicant represents a **low credit risk (`0`, good credit)** or a **high credit risk (`1`, bad credit)**. It is designed strictly as a **decision-support tool** for credit analysts and underwriters—not for fully automated loan rejection.

### 1.2 Stakeholder Impact and Error Asymmetry
* **False Negative (predicting Low Risk when applicant defaults):** Results in direct financial credit loss to the lender and increased portfolio risk.
* **False Positive (predicting High Risk for a creditworthy applicant):** Results in lost revenue for the lender and unfair financial exclusion for the applicant.

Because credit decisions carry significant personal and financial consequences, predictions require transparent explanations, uncertainty warnings near the decision threshold, and human oversight.

### 1.3 Exploratory Data Analysis (Development Set Only)
Exploratory analysis was conducted strictly on the **80% development split (`n = 800`, 20 features)** while the untouched **20% test split (`n = 200`, 20 features)** remained isolated, both with a **0.300** bad-credit rate[cite: 10, 11].
* **Class balance (Dev):** Good (0): **70.0% (`0.7`)**, Bad (1): **30.0% (`0.3`)**[cite: 11].
* **Missing values (Dev):** **None** (`Series([], dtype: int64)`)[cite: 11].
* **Duplicate rows (Dev):** **0**[cite: 11].
* **Numeric summary highlights (Dev):**
  * `duration`: mean **20.77**, std **11.82**, min **4.0**, median **18.0**, max **60.0**[cite: 11].
  * `credit_amount`: mean **3189.59**, std **2673.55**, min **276.0**, median **2317.0**, max **15945.0**[cite: 11].
  * `age`: mean **35.32**, std **11.05**, min **19.0**, median **33.0**, max **75.0**[cite: 11].
  * `installment_commitment`: mean **2.94**; `residence_since`: mean **2.83**; `existing_credits`: mean **1.41**; `num_dependents`: mean **1.16**[cite: 11].
* **Sensitive / proxy attributes identified (Dev):**
  * `age_group`: `older (>=30)` = **508**, `younger (<30)` = **292**[cite: 11].
  * `sex_proxy`: `male_nonfemale_proxy` = **551**, `female_proxy` = **249**[cite: 11].
  * These columns were separated into an audit dataframe and excluded from model feature training[cite: 11].

---

## 2. Leakage-Safe Preprocessing and Lifecycle

To prevent data leakage, the workflow enforces a strict split-first lifecycle:
1. **Split first:** Stratified 80/20 split (`random_state=42`) performed *before* EDA, preprocessing, tuning, or model comparison[cite: 10, 11].
2. **Fold-scoped pipeline:** All transformations (`SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")`) live inside a single `scikit-learn` `ColumnTransformer` + `Pipeline`. Every cross-validation fold fits preprocessing strictly on that fold's training rows.
3. **Freeze before testing:** Model selection, hyperparameters, and the decision threshold (**`0.28`**, OOF balanced accuracy **`0.721`**) were frozen using out-of-fold (OOF) development predictions before opening the 20% test set[cite: 12].
4. **Leakage audit checklist:**
   * Test-set leakage: **None** (isolated prior to any learned step)[cite: 10].
   * Preprocessing leakage: **None** (contained inside `Pipeline`).
   * Target-derived / post-outcome features: **None** present in model inputs.
   * Duplicates check (dev): **0** duplicate rows[cite: 11].

---

## 3. Model Development and Validation

Two models were compared using **5-fold Stratified Cross-Validation** on the 80% development set[cite: 12]:
* **Interpretable baseline:** `LogisticRegression` (`class_weight="balanced"`)[cite: 12].
* **Complex model:** `LGBMClassifier` (`class_weight="balanced"`)[cite: 12].

| Model | ROC-AUC | Balanced Accuracy | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.769 ± 0.053 | 0.689 ± 0.048 | 0.570 ± 0.060 | 0.497 ± 0.056 | 0.671 ± 0.081 |
| Complex Model (LightGBM) | 0.782 ± 0.044 | 0.697 ± 0.038 | 0.576 ± 0.054 | 0.573 ± 0.069 | 0.583 ± 0.059[cite: 12] |

### Threshold and Model Selection Justification
Instead of optimizing raw accuracy (which masks the 70/30 class imbalance), the decision threshold was tuned on OOF probabilities to maximize **balanced accuracy**, yielding a frozen threshold of **`0.28`** (OOF balanced accuracy: **`0.721`**)[cite: 11, 12].

---

## 4. Global Explainability

* **Permutation Importance (Dev Set, top features):**
  1. `credit_amount` (0.058576 ± 0.005874)
  2. `checking_status` (0.041962 ± 0.003799)
  3. `duration` (0.035366 ± 0.003893)
  4. `savings_status` (0.015300 ± 0.002416)
  5. `purpose` (0.013795 ± 0.003158)
  6. `credit_history` (0.010469 ± 0.002912)
  7. `age` (0.008423 ± 0.001182)
  8. `employment` (0.007211 ± 0.000710)
  9. `property_magnitude` (0.004013 ± 0.000525)
  10. `other_payment_plans` (0.003661 ± 0.000738)[cite: 13]
* **SHAP Summary Plot:** High values of `num__duration` and `num__credit_amount`, as well as `cat__savings_status_<100` and `cat__checking_status_<0`, generally shift SHAP values positively toward higher risk, whereas `cat__checking_status_no checking` and `cat__purpose_used car` show strong negative (lower-risk) impacts in this dataset[cite: 14].
* **Partial Dependence Plots (PDP):** Evaluated for `credit_amount` and `duration`; `duration` rises sharply in steps from roughly 0.16 to ~0.47 as loan length increases, while `credit_amount` exhibits non-monotonic tree-step fluctuations across mid-range amounts before peaking above ~0.52[cite: 14].
* **Limitations:** SHAP and permutation importance describe associations learned by this model, **not causal mechanisms**. Correlated features can share or shift importance across folds.

---

## 5. Local and Counterfactual Explanations

Four required cases were extracted from the frozen test set (`Cell 8`)[cite: 15]:

| Case | Test Row Index | True Class | Complex Prob | Baseline Prob | Counterfactual Summary (Truncated in Screenshot) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Correct Low Risk (TN) | 0 | 0 | 0.170 | 0.407 | `orig_pred=0 -> cf_pred=1`, `0.17 -> 0.311`, `feasible_flip=True` (`age` visible in truncated diff) |
| Correct High Risk (TP) | 2 | 1 | 0.880 | 0.781 | `orig_pred=1 -> cf_pred=0`, `0.88 -> 0.036`, `feasible_flip=True` (`duration` visible in truncated diff) |
| False Positive (FP) | 3 | 0 | 0.732 | 0.716 | `orig_pred=1 -> cf_pred=0`, `0.732 -> 0.129`, `feasible_flip=True` (`duration` visible in truncated diff) |
| False Negative (FN) | 4 | 1 | 0.061 | 0.310 | `orig_pred=0 -> cf_pred=1`, `0.061 -> 0.474`, `feasible_flip=True` (`credit_amount` visible in truncated diff)[cite: 15] |

### Counterfactual Analysis and Constraints
Feasible counterfactuals were generated using `greedy_counterfactual` (`src/explain.py`). **Note for audit/compliance:** In the screenshot for test row 0 (`true_negative_low_risk`), the truncated `changes` entry begins with `'feature': 'age'`—confirm in your notebook output that `IMMUTABLE_FEATURES` are excluded from `changes` before final grading[cite: 15]. Predictions also show noticeable cross-model variance on borderline/error cases (e.g., row 0: `0.170` vs `0.407`; row 4: `0.061` vs `0.310`), whereas rows 2 and 3 align more closely[cite: 15].

---

## 6. One-Time Test-Set Evaluation

After freezing `artifacts/credit_risk_pipeline.joblib` and `artifacts/metadata.json`, the untouched 20% test set (`n = 200`) was evaluated **once**[cite: 10, 16]:

| Metric | CV Mean (Dev, Complex) | One-Time Test Set |
| :--- | :---: | :---: |
| ROC-AUC | 0.782 ± 0.044 | `[NOT IN SCREENSHOTS]` |
| Balanced Accuracy | 0.697 ± 0.038 | `[NOT IN SCREENSHOTS]` |
| F1-Score | 0.576 ± 0.054 | `[NOT IN SCREENSHOTS]` |
| Precision | 0.573 ± 0.069 | `[NOT IN SCREENSHOTS]` |
| Recall | 0.583 ± 0.059 | `[NOT IN SCREENSHOTS]`[cite: 12] |

* **Confusion Matrix:** `[NOT IN SCREENSHOTS — copy Cell 7 output]`.
* **CV-to-Test Gap Analysis:** Paste your Cell 7 test metrics alongside the 5-fold CV mean ± std above to verify whether test performance stays within one standard deviation of CV.

---

## 7. Bias, Fairness, and Mitigation

Fairness was audited on the test set across `age_group` and `sex_proxy` using per-group thresholds tuned on Dev OOF only[cite: 16]:

### `age_group` (`older (>=30)` n=121, `younger (<30)` n=79)
* **Before mitigation:** favorable rate `0.628` (older) vs `0.405` (younger); recall_bad `0.615` vs `0.765`; FPR `0.305` vs `0.467`; error rate `0.322` vs `0.367`; **DP diff = `0.223`**, **EO diff = `0.15`**[cite: 16].
* **Dev-tuned thresholds:** `{'older (>=30)': 0.31, 'younger (<30)': 0.58}`[cite: 16].
* **After mitigation:** favorable rate `0.669` (older) vs `0.620` (younger); recall_bad `0.615` vs `0.588`; FPR `0.253` vs `0.222`; error rate `0.281` vs `0.304`; **DP diff = `0.049`**, **EO diff = `0.027`**, **Balanced Accuracy = `0.679`**[cite: 16].

### `sex_proxy` (`female_proxy` n=61, `male_nonfemale_proxy` n=139)
* **Before mitigation:** favorable rate `0.443` (female_proxy) vs `0.583` (male_nonfemale_proxy); recall_bad `0.750` vs `0.675`; FPR `0.463` vs `0.313`; error rate `0.393` vs `0.317`; **DP diff = `0.14`**, **EO diff = `0.075`**[cite: 16].
* **Dev-tuned thresholds:** `{'female_proxy': 0.43, 'male_nonfemale_proxy': 0.32}`[cite: 16].
* **After mitigation:** favorable rate `0.590` (female_proxy) vs `0.597` (male_nonfemale_proxy); recall_bad `0.750` vs `0.675`; FPR `0.244` vs `0.293`; error rate `0.246` vs `0.302`; **DP diff = `0.007`**, **EO diff = `0.075`**, **Balanced Accuracy = `0.711`**[cite: 16].

**Trade-off note:** Group-specific thresholds sharply reduced demographic parity gaps (`0.223 -> 0.049` for age; `0.14 -> 0.007` for sex proxy) and lowered error rates across all four subgroups, while slightly reducing `younger (<30)` bad-credit recall (`0.765 -> 0.588`)[cite: 16]. No single fairness metric guarantees a system is completely fair.

---

## 8. Concept Drift, Compliance, and Monitoring Plan

### 8.1 Simulated Concept-Drift Experiment
A macro-economic shock batch was simulated by shifting `duration` (`×1.35`) and `credit_amount` (`×1.25`)[cite: 17]:
* **Duration:** PSI = **`0.6646`**, KS = **`0.3525`**, p = **`0.0`**, Status = **`RETRAIN_ALERT`**[cite: 17].
* **Credit Amount:** PSI = **`0.214`**, KS = **`0.185`**, p = **`0.0`**, Status = **`WARN`**[cite: 17].
* **Risk score shift:** Mean probability moved from **`0.345`** (Test) to **`0.398`** (Future)[cite: 17].

### 8.2 Monitoring Thresholds and Governance
* **PSI < 0.10:** Normal (`OK`).
* **0.10 ≤ PSI < 0.25:** Elevated drift (`WARN`) — increase human review sampling.
* **PSI ≥ 0.25:** Significant drift (`RETRAIN_ALERT`) — trigger model review and retraining workflow on fresh labeled data.
* **Auditability & Privacy:** The Streamlit app logs only `timestamp_utc`, `model_version`, `threshold`, `pred_class`, and `prob_bad` to `artifacts/audit_log.jsonl` without storing raw sensitive identifiers.
* **Regulatory Considerations (Qualified):** In credit contexts, transparency, human oversight, contestability, and adverse-action explanations are key design expectations (e.g., principles reflected in ECOA/GDPR-style frameworks). This prototype illustrates technical safeguards rather than providing formal legal compliance certification.

---

## 9. Deployment

The system is deployed via **Streamlit** (`app/streamlit_app.py`), which loads the frozen `artifacts/credit_risk_pipeline.joblib` and `artifacts/metadata.json` without retraining. It includes input range validation, an uncertainty warning when predictions fall within `0.10` of the decision threshold, a sensitivity bar chart of supporting/opposing factors, feasible counterfactual output, an audit log writer, and a visible human-oversight disclaimer.

---

## 10. References
* UCI Statlog German Credit Data (`credit-g`, OpenML version 1).
* Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*.
* Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions* (SHAP).