"""Grad-CAM explainability for binary mammography classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.preprocessing.mammogram_transforms import LetterboxResizePad, resolve_cached_or_raw_path
from src.utils.config import PROJECT_ROOT


class GradCAM:
    """Gradient-weighted Class Activation Mapping for single-logit binary classifiers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_inputs: Any,
        grad_outputs: tuple[torch.Tensor, ...],
    ) -> None:
        self._gradients = grad_outputs[0].detach()

    def remove_hooks(self) -> None:
        """Detach PyTorch forward and backward hooks cleanly."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        """Compute normalized (H, W) Grad-CAM heatmap in [0, 1] and malignant probability."""
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(f"Expected input tensor shape (1, C, H, W), got {tuple(input_tensor.shape)}")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor).squeeze()
        prob = float(torch.sigmoid(logits).detach().cpu().item())
        logits.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        # Global average pool gradients over spatial dimensions -> channel weights (1, C, 1, 1)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_upsampled = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam_upsampled.squeeze().detach().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)
        return cam_np, prob


def select_representative_cases(
    pred_df: pd.DataFrame,
    n_per_group: int = 4,
) -> pd.DataFrame:
    """Select representative TP, TN, FP, and FN examples sorted by confidence."""
    groups: list[pd.DataFrame] = []
    tp = pred_df[(pred_df["true_label"] == 1) & (pred_df["pred_label"] == 1)].sort_values(
        "prob_malignant", ascending=False
    )
    tn = pred_df[(pred_df["true_label"] == 0) & (pred_df["pred_label"] == 0)].sort_values(
        "prob_malignant", ascending=True
    )
    fp = pred_df[(pred_df["true_label"] == 0) & (pred_df["pred_label"] == 1)].sort_values(
        "prob_malignant", ascending=False
    )
    fn = pred_df[(pred_df["true_label"] == 1) & (pred_df["pred_label"] == 0)].sort_values(
        "prob_malignant", ascending=True
    )
    for outcome, sub in (("TP", tp), ("TN", tn), ("FP", fp), ("FN", fn)):
        if not sub.empty:
            picked = sub.head(n_per_group).copy()
            picked["outcome_group"] = outcome
            groups.append(picked)
    return pd.concat(groups, ignore_index=True) if groups else pd.DataFrame()


def generate_gradcam_visualizations(
    model: nn.Module,
    pred_df: pd.DataFrame,
    transform: Any,
    device: torch.device,
    output_dir: Path,
    split_name: str,
    input_size: int = 512,
    cache_dir: Path | None = None,
    n_per_group: int = 4,
) -> Path:
    """Generate Grad-CAM panels for representative TP/TN/FP/FN cases without touching raw images."""
    out_dir = output_dir / "gradcam" / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_representative_cases(pred_df, n_per_group=n_per_group)
    if selected.empty:
        summary_path = out_dir / "gradcam_summary.csv"
        pd.DataFrame().to_csv(summary_path, index=False)
        return summary_path

    cam_engine = GradCAM(model=model, target_layer=model.target_cam_layer)
    letterbox = LetterboxResizePad(target_size=input_size, fill=0)
    summary_rows: list[dict[str, Any]] = []

    try:
        for _, row in selected.iterrows():
            img_id = str(row["image_id"])
            raw_rel = str(row["jpeg_path"])
            src_path = resolve_cached_or_raw_path(
                image_id=img_id,
                raw_rel_path=raw_rel,
                project_root=PROJECT_ROOT,
                cache_dir=cache_dir,
            )
            with Image.open(src_path) as im:
                im.load()
                gray_disp = letterbox(im.convert("L"))
                tensor = transform(im.convert("L")).unsqueeze(0).to(device)

            heatmap, prob = cam_engine.generate(tensor)
            disp_arr = np.asarray(gray_disp, dtype=np.float32) / 255.0

            fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
            axes[0].imshow(disp_arr, cmap="gray")
            axes[0].set_title("Input Mammogram (Letterboxed)")
            axes[0].axis("off")

            axes[1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
            axes[1].set_title("Grad-CAM Heatmap")
            axes[1].axis("off")

            axes[2].imshow(disp_arr, cmap="gray")
            axes[2].imshow(heatmap, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
            axes[2].set_title(
                f"{row['outcome_group']} | y={int(row['true_label'])} | "
                f"p={prob:.3f} | pred={int(row['pred_label'])}"
            )
            axes[2].axis("off")

            fig.suptitle(
                f"{img_id} | {row.get('patient_id', '')} | "
                f"{row.get('laterality', '')} {row.get('image_view', '')} | "
                f"{row.get('dataset_types', '')}",
                fontsize=10,
            )
            fig.tight_layout()
            vis_path = out_dir / f"{row['outcome_group']}_{img_id}.png"
            fig.savefig(vis_path, dpi=150)
            plt.close(fig)

            summary_rows.append(
                {
                    "outcome_group": row["outcome_group"],
                    "image_id": img_id,
                    "patient_id": row.get("patient_id"),
                    "true_label": int(row["true_label"]),
                    "pred_label": int(row["pred_label"]),
                    "prob_malignant": round(prob, 5),
                    "image_view": row.get("image_view"),
                    "laterality": row.get("laterality"),
                    "dataset_types": row.get("dataset_types"),
                    "visualization_path": str(vis_path),
                }
            )
    finally:
        cam_engine.remove_hooks()

    summary_path = out_dir / "gradcam_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    return summary_path
