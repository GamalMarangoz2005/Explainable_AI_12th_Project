import numpy as np
from scipy.stats import ks_2samp

def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

def drift_report(ref_col: np.ndarray, cur_col: np.ndarray) -> dict:
    psi = compute_psi(ref_col, cur_col)
    ks_stat, ks_p = ks_2samp(ref_col, cur_col)
    status = "OK" if psi < 0.1 else ("WARN" if psi < 0.25 else "RETRAIN_ALERT")
    return {
        "psi": round(psi, 4),
        "ks_stat": round(float(ks_stat), 4),
        "ks_p_value": round(float(ks_p), 4),
        "status": status,
    }