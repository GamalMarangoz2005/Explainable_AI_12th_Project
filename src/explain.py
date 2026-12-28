import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from src.config import IMMUTABLE_FEATURES

def select_four_cases(X_test: pd.DataFrame, y_test: pd.Series, probs: np.ndarray, threshold: float) -> dict[str, int]:
    preds = (probs >= threshold).astype(int)
    y_arr = y_test.to_numpy()

    cases = {
        "true_negative_low_risk": int(np.where((y_arr == 0) & (preds == 0))[0][0]),
        "true_positive_high_risk": int(np.where((y_arr == 1) & (preds == 1))[0][0]),
        "false_positive": int(np.where((y_arr == 0) & (preds == 1))[0][0]),
        "false_negative": int(np.where((y_arr == 1) & (preds == 0))[0][0]),
    }
    return cases

def greedy_counterfactual(
    pipeline: Pipeline,
    row: pd.Series,
    threshold: float,
    numeric_bounds: dict[str, tuple[float, float]],
    step_fractions: tuple[float, ...] = (0.1, 0.25, 0.5),
    max_changes: int = 3,
) -> dict:
    """
    Finds a minimal feasible counterfactual by perturbing only mutable numeric features
    until the predicted risk class flips. Never modifies immutable attributes.
    """
    orig_df = pd.DataFrame([row])
    orig_prob = float(pipeline.predict_proba(orig_df)[:, 1][0])
    orig_pred = int(orig_prob >= threshold)
    target_pred = 1 - orig_pred

    candidate = row.copy()
    changes = []

    mutable_num_cols = [
        c for c, (lo, hi) in numeric_bounds.items()
        if c in row.index and c not in IMMUTABLE_FEATURES and pd.api.types.is_numeric_dtype(type(row[c])) or c in numeric_bounds
    ]

    for _ in range(max_changes):
        best_col, best_val, best_prob, best_delta = None, None, orig_prob, float("inf")
        for col in mutable_num_cols:
            lo, hi = numeric_bounds[col]
            cur_val = float(candidate[col])
            span = max(hi - lo, 1e-6)
            for frac in step_fractions:
                for direction in (-1.0, 1.0):
                    new_val = float(np.clip(cur_val + direction * frac * span, lo, hi))
                    trial = candidate.copy()
                    trial[col] = new_val
                    p = float(pipeline.predict_proba(pd.DataFrame([trial]))[:, 1][0])
                    improved = (p < threshold) if target_pred == 0 else (p >= threshold)
                    gap = abs(p - threshold) + 0.25 * abs(new_val - cur_val) / span
                    if improved and gap < best_delta:
                        best_col, best_val, best_prob, best_delta = col, new_val, p, gap
        if best_col is not None:
            changes.append({"feature": best_col, "from": candidate[best_col], "to": round(best_val, 2)})
            candidate[best_col] = best_val
            break
    final_prob = float(pipeline.predict_proba(pd.DataFrame([candidate]))[:, 1][0])
    return {
        "original_pred": orig_pred,
        "counterfactual_pred": int(final_prob >= threshold),
        "original_prob": round(orig_prob, 3),
        "counterfactual_prob": round(final_prob, 3),
        "feasible_flip": int(final_prob >= threshold) == target_pred,
        "changes": changes,
    }