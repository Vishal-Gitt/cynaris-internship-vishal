"""Evaluation metrics, threshold tuning and bootstrap intervals for MedScan."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _safe_div(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def _f1_from_counts(tp: int, fp: int, fn: int) -> float | None:
    return _safe_div(2.0 * tp, 2.0 * tp + fp + fn)


def _validate_inputs(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    raw_truth = np.asarray(y_true)
    probs = np.asarray(y_prob, dtype=np.float64)
    if raw_truth.ndim != 1 or probs.ndim != 1:
        raise ValueError("y_true and y_prob must be 1D arrays")
    if raw_truth.size == 0 or raw_truth.shape != probs.shape:
        raise ValueError("y_true and y_prob must be non-empty arrays with matching shape")
    if raw_truth.dtype.kind not in ("i", "u", "b"):
        raise ValueError("y_true must contain integer or boolean binary labels")
    truth = raw_truth.astype(np.int64)
    if not set(np.unique(truth)).issubset({0, 1}):
        raise ValueError("y_true must contain binary labels {0, 1}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("y_prob must contain only finite numbers")
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("y_prob values must stay within [0, 1]")
    return truth, probs


def binary_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
    has_covid_labels: bool = False,
) -> dict:
    """Compute Week 1 protocol metrics with Pneumonia (1) as the positive class."""
    truth, probs = _validate_inputs(y_true, y_prob)
    if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be finite and within [0, 1]")

    preds = (probs >= threshold).astype(np.int64)
    tp = int(np.sum((truth == 1) & (preds == 1)))
    tn = int(np.sum((truth == 0) & (preds == 0)))
    fp = int(np.sum((truth == 0) & (preds == 1)))
    fn = int(np.sum((truth == 1) & (preds == 0)))

    pneumonia_f1 = _f1_from_counts(tp, fp, fn)
    normal_f1 = _f1_from_counts(tn, fn, fp)
    if pneumonia_f1 is not None and normal_f1 is not None:
        macro_f1 = float((pneumonia_f1 + normal_f1) / 2.0)
    else:
        macro_f1 = None

    roc_auc = float(roc_auc_score(truth, probs)) if len(np.unique(truth)) == 2 else None

    return {
        "roc_auc": roc_auc,
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support_normal": tn + fp,
        "support_pneumonia": tp + fn,
        "pneumonia_f1": pneumonia_f1,
        "macro_f1": macro_f1,
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "pneumonia_fnr": _safe_div(fn, fn + tp),
        "covid_fnr": None,
        "covid_fnr_status": (
            "pending evaluation" if has_covid_labels else "unavailable (binary dataset)"
        ),
    }


def select_threshold(y_true, y_prob, grid_steps: int = 101) -> float:
    """Pick the threshold maximizing Pneumonia F1, favoring higher sensitivity and proximity to 0.5."""
    truth, probs = _validate_inputs(y_true, y_prob)
    if len(np.unique(truth)) < 2:
        raise ValueError("select_threshold requires both classes {0, 1}")
    if grid_steps < 2:
        raise ValueError("grid_steps must be at least 2")

    best_th = 0.5
    best_key = (-1.0, -1.0, -1.0)
    for th in np.linspace(0.0, 1.0, grid_steps):
        res = binary_metrics(truth, probs, threshold=float(th))
        f1 = res["pneumonia_f1"] if res["pneumonia_f1"] is not None else -1.0
        sens = res["sensitivity"] if res["sensitivity"] is not None else -1.0
        key = (round(f1, 12), round(sens, 12), -round(abs(float(th) - 0.5), 12))
        if key > best_key:
            best_key = key
            best_th = float(th)
    return best_th


def bootstrap_auc_ci(
    y_true,
    y_prob,
    groups=None,
    n_resamples: int = 500,
    seed: int = 42,
) -> dict:
    """Estimate a 95% bootstrap interval for ROC-AUC (patient- or image-level)."""
    truth, probs = _validate_inputs(y_true, y_prob)
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    rng = np.random.default_rng(seed)

    scores: list[float] = []
    if groups is not None:
        if len(groups) != len(truth):
            raise ValueError("groups must have the same length as y_true")
        if any(g is None or str(g).strip() == "" for g in groups):
            raise ValueError("groups cannot contain empty or None values")
        group_arr = np.asarray([str(g) for g in groups])
        unique_groups = np.unique(group_arr)
        by_group = {g: np.flatnonzero(group_arr == g) for g in unique_groups}
        level = "patient"
        for _ in range(n_resamples):
            picked = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([by_group[g] for g in picked])
            if len(np.unique(truth[idx])) == 2:
                scores.append(float(roc_auc_score(truth[idx], probs[idx])))
    else:
        level = "image"
        for _ in range(n_resamples):
            idx = rng.integers(0, len(truth), size=len(truth))
            if len(np.unique(truth[idx])) == 2:
                scores.append(float(roc_auc_score(truth[idx], probs[idx])))

    if not scores:
        return {"low": None, "high": None, "level": level, "valid_resamples": 0}
    low, high = np.percentile(scores, [2.5, 97.5])
    return {
        "low": float(low),
        "high": float(high),
        "level": level,
        "valid_resamples": len(scores),
    }
