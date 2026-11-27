"""PyTorch binary mammogram training engine with AMP, class-imbalance pos_weight, and early stopping."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config.e1_config import E1ExperimentConfig
from src.evaluation.evaluator import predict_loader
from src.evaluation.metrics import compute_binary_metrics


def compute_pos_weight_from_train_df(train_df: pd.DataFrame) -> float:
    """Compute BCE positive class weight `n_neg / n_pos` strictly from training split."""
    n_pos = int((train_df["image_binary_label"] == 1).sum())
    n_neg = int((train_df["image_binary_label"] == 0).sum())
    if n_pos <= 0:
        raise ValueError("Training set contains zero positive samples.")
    return float(n_neg / n_pos)


def estimate_memory_profile(
    model: nn.Module,
    input_size: int,
    batch_size: int,
    use_amp: bool,
) -> dict[str, float]:
    """Estimate static parameter/optimizer footprint and approximate activation memory."""
    n_params = sum(p.numel() for p in model.parameters())
    param_mb = (n_params * 4) / (1024**2)
    grad_mb = param_mb
    adam_state_mb = param_mb * 2  # m and v in fp32
    # Empirical DenseNet-121 dense feature concat factor (~325 MB/img AMP, ~600 MB/img FP32 at 512x512)
    bytes_per_el = 2 if use_amp else 4
    input_tensor_mb = (batch_size * 3 * input_size * input_size * bytes_per_el) / (1024**2)
    est_activations_mb = (batch_size * (input_size / 512) ** 2) * (325.0 if use_amp else 600.0)
    return {
        "total_params_millions": round(n_params / 1e6, 3),
        "weights_fp32_mb": round(param_mb, 2),
        "gradients_fp32_mb": round(grad_mb, 2),
        "adamw_states_mb": round(adam_state_mb, 2),
        "input_batch_mb": round(input_tensor_mb, 2),
        "est_peak_vram_mb": round(param_mb + grad_mb + adam_state_mb + est_activations_mb + 120.0, 1),
    }


def run_small_batch_smoke_test(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    pos_weight: float,
    use_amp: bool = True,
    max_batches: int = 2,
) -> dict[str, Any]:
    """Execute a small-batch forward + backward + optimizer + val-eval smoke test."""
    amp_enabled = bool(use_amp and device.type == "cuda")
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    model.train()
    train_losses: list[float] = []
    batch_shapes: list[list[int]] = []

    for step_idx, batch in enumerate(train_loader):
        if step_idx >= max_batches:
            break
        inputs, labels = batch[0].to(device), batch[1].to(device)
        batch_shapes.append(list(inputs.shape))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(inputs).squeeze(1)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        train_losses.append(float(loss.detach().cpu().item()))

    model.eval()
    val_logits_count = 0
    with torch.no_grad():
        for step_idx, batch in enumerate(val_loader):
            if step_idx >= 1:
                break
            inputs = batch[0].to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(inputs).squeeze(1)
            val_logits_count += int(logits.shape[0])

    elapsed = time.perf_counter() - t0
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "device": str(device),
        "amp_enabled": amp_enabled,
        "train_batches_tested": len(train_losses),
        "train_batch_shapes": batch_shapes,
        "train_losses": [round(x, 5) for x in train_losses],
        "val_samples_tested": val_logits_count,
        "peak_vram_allocated_mib": peak_vram_mib,
        "smoke_test_seconds": round(elapsed, 3),
        "all_finite": all(np.isfinite(train_losses)),
    }


def save_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    """Save training/validation loss and ROC-AUC/PR-AUC epoch plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCEWithLogits Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["val_roc_auc"], marker="o", label="Val ROC-AUC")
    axes[1].plot(history_df["epoch"], history_df["val_pr_auc"], marker="s", label="Val PR-AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Discrimination Metrics")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_e1_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_df: pd.DataFrame,
    config: E1ExperimentConfig,
    device: torch.device,
    output_dir: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Train binary classifier with early stopping and best-checkpoint persistence."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    amp_enabled = bool(config.use_amp and device.type == "cuda")
    model = model.to(device)

    pos_weight = compute_pos_weight_from_train_df(train_df) if config.use_pos_weight else 1.0
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.num_epochs), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_score = -float("inf")
    best_epoch = -1
    epochs_without_improve = 0
    history_rows: list[dict[str, Any]] = []
    best_ckpt_path = ckpt_dir / "best_model.pt"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, config.num_epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        total_samples = 0

        for step_idx, batch in enumerate(train_loader):
            inputs = batch[0].to(device, non_blocking=False)
            labels = batch[1].to(device, non_blocking=False)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(inputs).squeeze(1)
                raw_loss = criterion(logits, labels)
                scaled_loss = raw_loss / max(1, config.grad_accum_steps)

            scaler.scale(scaled_loss).backward()
            running_loss += float(raw_loss.detach().cpu().item()) * inputs.size(0)
            total_samples += inputs.size(0)

            is_accum_boundary = ((step_idx + 1) % max(1, config.grad_accum_steps) == 0) or (
                (step_idx + 1) == len(train_loader)
            )
            if is_accum_boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        train_loss = running_loss / max(1, total_samples)

        # Validation pass
        val_pred_df = predict_loader(model=model, loader=val_loader, device=device, use_amp=amp_enabled)
        with torch.no_grad():
            val_logits_t = torch.tensor(
                val_pred_df["logit"].to_numpy(), dtype=torch.float32, device=device
            )
            val_labels_t = torch.tensor(
                val_pred_df["true_label"].to_numpy(), dtype=torch.float32, device=device
            )
            val_loss = float(criterion(val_logits_t, val_labels_t).cpu().item())

        val_metrics = compute_binary_metrics(
            val_pred_df["true_label"].to_numpy(),
            val_pred_df["prob_malignant"].to_numpy(),
            threshold=0.5,
        )
        monitor_val = float(val_metrics[config.early_stopping_metric])
        ep_sec = time.perf_counter() - ep_start

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_accuracy_05": val_metrics["accuracy"],
            "val_f1_05": val_metrics["f1"],
            "val_sensitivity_05": val_metrics["recall_sensitivity"],
            "val_specificity_05": val_metrics["specificity"],
            "epoch_seconds": round(ep_sec, 2),
        }
        history_rows.append(row)
        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(output_dir / "training_history.csv", index=False)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | val_roc_auc=%.4f | "
            "val_pr_auc=%.4f | val_f1@0.5=%.4f | %.1fs",
            epoch,
            config.num_epochs,
            train_loss,
            val_loss,
            val_metrics["roc_auc"],
            val_metrics["pr_auc"],
            val_metrics["f1"],
            ep_sec,
        )

        if monitor_val > best_score:
            best_score = monitor_val
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "pos_weight": pos_weight,
                    "val_metrics_05": val_metrics,
                    "config": config.to_dict(),
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= config.early_stopping_patience:
                logger.info(
                    "Early stopping triggered at epoch %d (best epoch=%d, best %s=%.4f)",
                    epoch,
                    best_epoch,
                    config.early_stopping_metric,
                    best_score,
                )
                break

    history_df = pd.DataFrame(history_rows)
    save_training_curves(history_df, output_dir / "plots" / "training_curves.png")
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "monitored_metric": config.early_stopping_metric,
        "pos_weight": pos_weight,
        "epochs_completed": len(history_rows),
        "best_checkpoint": str(best_ckpt_path),
        "peak_vram_allocated_mib": peak_vram_mib,
    }
