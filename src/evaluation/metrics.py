"""Binary classification metrics and validation-only threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute binary classification metrics including sensitivity, specificity, ROC-AUC, PR-AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    n_samples = int(len(y_true_arr))
    n_pos = int((y_true_arr == 1).sum())
    n_neg = int((y_true_arr == 0).sum())

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    sensitivity = float(recall_score(y_true_arr, y_pred, zero_division=0))

    has_both_classes = (n_pos > 0) and (n_neg > 0)
    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else float("nan")
    )
    pr_auc = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if n_pos > 0
        else float("nan")
    )

    return {
        "n_samples": n_samples,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall_sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_validation_threshold(
    val_true: np.ndarray,
    val_prob: np.ndarray,
    strategy: str = "youden_j",
) -> float:
    """Select decision threshold strictly from validation predictions."""
    y_true_arr = np.asarray(val_true, dtype=int)
    y_prob_arr = np.asarray(val_prob, dtype=float)

    if len(np.unique(y_true_arr)) < 2:
        return 0.5

    if strategy == "fixed_0.5":
        return 0.5

    if strategy == "youden_j":
        fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)
        # Exclude inf threshold at index 0 if present
        finite_mask = np.isfinite(thresholds)
        if not np.any(finite_mask):
            return 0.5
        j_scores = tpr[finite_mask] - fpr[finite_mask]
        best_idx = int(np.argmax(j_scores))
        return float(thresholds[finite_mask][best_idx])

    if strategy == "f1_optimal":
        candidate_thresholds = np.linspace(0.05, 0.95, 181)
        best_thr = 0.5
        best_f1 = -1.0
        for thr in candidate_thresholds:
            f1 = float(f1_score(y_true_arr, (y_prob_arr >= thr).astype(int), zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        return best_thr

    raise ValueError(f"Unsupported threshold_strategy: {strategy}")
