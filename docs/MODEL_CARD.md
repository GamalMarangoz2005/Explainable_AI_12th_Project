- **Model Details**: Leakage-safe scikit-learn `Pipeline` (`ColumnTransformer` + `LogisticRegression` baseline / `LGBMClassifier` final model), versioned with fixed seed `42`.

- **Intended Use & Users**: Decision-support triage for credit analysts; not automated final rejection or legal compliance certification.

- **Data**: UCI Statlog German Credit Data (`credit-g`), stratified 80/20 split prior to any learned fitting.

- **Metrics & Fairness**: Report CV mean ± std and one-time test ROC-AUC, balanced accuracy, F1, recall, confusion matrix, demographic parity difference, and equal-opportunity difference after running the notebook.

- **Limitations & Monitoring**: Small historical sample size, proxy demographic slices (`age_group`, `sex_proxy`), SHAP/LIME approximations are non-causal, and PSI ≥ 0.25 triggers drift escalation.