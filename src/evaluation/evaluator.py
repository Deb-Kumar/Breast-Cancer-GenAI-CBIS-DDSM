"""Model evaluation, subgroup analysis, and diagnostic plot generation for E1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_binary_metrics, select_validation_threshold


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> pd.DataFrame:
    """Run deterministic inference on an evaluation DataLoader returning predictions DataFrame."""
    model.eval()
    rows: list[dict[str, Any]] = []
    amp_enabled = bool(use_amp and device.type == "cuda")

    for batch in loader:
        if len(batch) == 3:
            inputs, labels, meta = batch
        else:
            inputs, labels = batch
            meta = None

        inputs = inputs.to(device, non_blocking=False)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(inputs).squeeze(1)
            probs = torch.sigmoid(logits)

        probs_np = probs.detach().cpu().numpy().astype(float)
        logits_np = logits.detach().cpu().numpy().astype(float)
        labels_np = labels.detach().cpu().numpy().astype(int)

        for i in range(len(probs_np)):
            rec: dict[str, Any] = {
                "true_label": int(labels_np[i]),
                "logit": float(logits_np[i]),
                "prob_malignant": float(probs_np[i]),
            }
            if meta is not None:
                for key, vals in meta.items():
                    val = vals[i]
                    if hasattr(val, "item"):
                        val = val.item()
                    rec[key] = val
            rows.append(rec)

    return pd.DataFrame(rows)


def compute_subgroup_metrics(
    pred_df: pd.DataFrame,
    threshold: float,
    subgroup_cols: tuple[str, ...] = (
        "image_view",
        "laterality",
        "dataset_types",
        "breast_density",
        "has_mixed_binary_labels",
    ),
) -> pd.DataFrame:
    """Compute binary metrics broken down by clinical/dataset subgroups."""
    records: list[dict[str, Any]] = []
    for col in subgroup_cols:
        if col not in pred_df.columns:
            continue
        for val, grp in pred_df.groupby(col, dropna=False, sort=True):
            metrics = compute_binary_metrics(
                grp["true_label"].to_numpy(),
                grp["prob_malignant"].to_numpy(),
                threshold=threshold,
            )
            records.append({"subgroup_column": col, "subgroup_value": str(val), **metrics})
    return pd.DataFrame(records)


def save_evaluation_plots(
    pred_df: pd.DataFrame,
    threshold: float,
    output_dir: Path,
    split_name: str,
) -> dict[str, str]:
    """Generate and save Confusion Matrix, ROC curve, and Precision-Recall curve PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = pred_df["true_label"].to_numpy(dtype=int)
    y_prob = pred_df["prob_malignant"].to_numpy(dtype=float)
    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)

    # 1. Confusion Matrix
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Pred Benign (0)", "Pred Malignant (1)"],
        yticklabels=["True Benign (0)", "True Malignant (1)"],
        title=f"{split_name.upper()} Confusion Matrix (thr={threshold:.3f})",
    )
    thresh_color = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for r in range(2):
        for c in range(2):
            ax.text(
                c,
                r,
                f"{cm[r, c]}",
                ha="center",
                va="center",
                color="white" if cm[r, c] > thresh_color else "black",
                fontsize=12,
                fontweight="bold",
            )
    fig.tight_layout()
    cm_path = output_dir / f"confusion_matrix_{split_name}.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random (0.50)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"{split_name.upper()} ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    roc_path = output_dir / f"roc_curve_{split_name}.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    # 3. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    if metrics["n_pos"] > 0:
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        baseline = metrics["n_pos"] / metrics["n_samples"]
        ax.plot(rec, prec, lw=2, label=f"PR-AUC = {metrics['pr_auc']:.4f}")
        ax.axhline(
            baseline, linestyle="--", color="gray", lw=1, label=f"Prevalence ({baseline:.3f})"
        )
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title(f"{split_name.upper()} Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    pr_path = output_dir / f"pr_curve_{split_name}.png"
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)

    return {
        "confusion_matrix": str(cm_path),
        "roc_curve": str(roc_path),
        "pr_curve": str(pr_path),
    }


def evaluate_and_save_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    split_name: str,
    threshold: float | None = None,
    threshold_strategy: str = "youden_j",
    use_amp: bool = True,
) -> dict[str, Any]:
    """Run full evaluation, calibrate threshold (if val & None), compute subgroups, and save outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_df = predict_loader(model=model, loader=loader, device=device, use_amp=use_amp)

    y_true = pred_df["true_label"].to_numpy(dtype=int)
    y_prob = pred_df["prob_malignant"].to_numpy(dtype=float)

    if threshold is None:
        if split_name != "val":
            raise ValueError(
                "Threshold must be fixed from validation set before evaluating non-val splits."
            )
        chosen_threshold = select_validation_threshold(
            y_true, y_prob, strategy=threshold_strategy
        )
    else:
        chosen_threshold = float(threshold)

    pred_df["pred_label_at_0_5"] = (pred_df["prob_malignant"] >= 0.5).astype(int)
    pred_df["pred_label"] = (pred_df["prob_malignant"] >= chosen_threshold).astype(int)
    pred_df["decision_threshold"] = chosen_threshold

    metrics_at_chosen = compute_binary_metrics(y_true, y_prob, threshold=chosen_threshold)
    metrics_at_05 = compute_binary_metrics(y_true, y_prob, threshold=0.5)

    pred_csv = output_dir / f"predictions_{split_name}.csv"
    pred_df.to_csv(pred_csv, index=False)

    subgroups_df = compute_subgroup_metrics(pred_df, threshold=chosen_threshold)
    subgroups_csv = output_dir / f"subgroups_{split_name}.csv"
    subgroups_df.to_csv(subgroups_csv, index=False)

    plot_paths = save_evaluation_plots(
        pred_df=pred_df,
        threshold=chosen_threshold,
        output_dir=output_dir / "plots",
        split_name=split_name,
    )

    summary = {
        "split": split_name,
        "decision_threshold": chosen_threshold,
        "threshold_strategy": threshold_strategy if threshold is None else "locked_from_val",
        "metrics_at_chosen_threshold": metrics_at_chosen,
        "metrics_at_0_5": metrics_at_05,
        "predictions_csv": str(pred_csv),
        "subgroups_csv": str(subgroups_csv),
        "plots": plot_paths,
    }
    metrics_json = output_dir / f"metrics_{split_name}.json"
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
