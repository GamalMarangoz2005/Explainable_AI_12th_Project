import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

def group_fairness_table(y_true: np.ndarray, y_pred: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    rows = []
    for g in sorted(groups.dropna().unique()):
        mask = (groups == g).to_numpy()
        yt, yp = y_true[mask], y_pred[mask]
        favorable_rate = float(np.mean(yp == 0))  # low-risk approval proxy
        tpr = float(recall_score(yt, yp, zero_division=0))
        fp = np.sum((yt == 0) & (yp == 1))
        tn = np.sum((yt == 0) & (yp == 0))
        fpr = float(fp / max(fp + tn, 1))
        err = float(np.mean(yt != yp))
        rows.append({
            "group": g, "n": int(mask.sum()),
            "favorable_rate": round(favorable_rate, 3),
            "recall_bad": round(tpr, 3),
            "fpr": round(fpr, 3),
            "error_rate": round(err, 3),
        })
    df = pd.DataFrame(rows)
    dp_diff = float(df["favorable_rate"].max() - df["favorable_rate"].min())
    eo_diff = float(df["recall_bad"].max() - df["recall_bad"].min())
    df.attrs["demographic_parity_diff"] = round(dp_diff, 3)
    df.attrs["equal_opportunity_diff"] = round(eo_diff, 3)
    return df

def tune_group_thresholds(y_true: np.ndarray, probs: np.ndarray, groups: pd.Series, grid=np.linspace(0.3, 0.7, 41)) -> dict[str, float]:
    """Post-processing mitigation: per-group threshold minimizing balanced error."""
    thresholds = {}
    for g in sorted(groups.dropna().unique()):
        mask = (groups == g).to_numpy()
        yt, pr = y_true[mask], probs[mask]
        best_t, best_score = 0.5, -1.0
        for t in grid:
            yp = (pr >= t).astype(int)
            tpr = recall_score(yt, yp, zero_division=0)
            tnr = recall_score(1 - yt, 1 - yp, zero_division=0)
            score = 0.5 * (tpr + tnr)
            if score > best_score:
                best_score, best_t = score, float(t)
        thresholds[str(g)] = round(best_t, 3)
    return thresholds