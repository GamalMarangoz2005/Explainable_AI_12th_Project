import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

GERMAN_COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment_since", "installment_rate",
    "personal_status_sex", "other_debtors", "residence_since", "property",
    "age_years", "other_installment_plans", "housing", "existing_credits",
    "job", "num_dependents", "telephone", "foreign_worker", "target_raw"
]

def load_german_credit(local_csv: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """
    Loads UCI Statlog German Credit Data.
    Target convention: 1 = High Risk (Bad credit), 0 = Low Risk (Good credit).
    """
    if local_csv:
        df = pd.read_csv(local_csv, sep=r"\s+", header=None, names=GERMAN_COLUMNS)
        # Statlog raw: 1 = good, 2 = bad -> map to 1 = bad (high risk), 0 = good (low risk)
        y = (df.pop("target_raw") == 2).astype(int)
    else:
        bunch = fetch_openml(name="credit-g", version=1, as_frame=True)
        df = bunch.data.copy()
        # OpenML 'credit-g': 'bad' = high risk (1), 'good' = low risk (0)
        y = (bunch.target.astype(str).str.lower() == "bad").astype(int)

    # Derive explicit fairness audit slices (kept outside model feature matrix)
    age_col = "age" if "age" in df.columns else "age_years"
    df = df.copy()
    df["age_group"] = np.where(df[age_col] < 30, "younger (<30)", "older (>=30)")
    if "personal_status" in df.columns:
        df["sex_proxy"] = np.where(
            df["personal_status"].astype(str).str.contains("female", case=False),
            "female_proxy", "male_nonfemale_proxy"
        )
    else:
        df["sex_proxy"] = "unspecified"
    return df, y