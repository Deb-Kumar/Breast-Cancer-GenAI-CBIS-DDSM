"""Unit and integration tests for Phase 2 (E1) Real-Only Baseline Classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from src.config.e1_config import E1ExperimentConfig
from src.datasets.mammogram_dataset import (
    CBISDDSMUniqueImageDataset,
    load_and_validate_unique_split,
    verify_zero_split_leakage,
)
from src.evaluation.metrics import compute_binary_metrics, select_validation_threshold
from src.explainability.gradcam import GradCAM
from src.models.factory import build_classifier, count_parameters
from src.preprocessing.mammogram_transforms import (
    GrayscaleToThreeChannelTensor,
    LetterboxResizePad,
    build_e1_transform,
)
from src.utils.config import SPLITS_DIR


def test_letterbox_preserves_aspect_ratio_and_channels() -> None:
    # Tall mammogram-like aspect ratio (3000x5000 -> scaled 300x500 -> padded 512x512)
    arr = np.full((500, 300), 180, dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")

    pad_only = LetterboxResizePad(target_size=512, fill=0)(img)
    pad_arr = np.asarray(pad_only)
    assert pad_arr.shape == (512, 512)
    # 300 * (512/500) = 307px width -> ~102px black padding on left & right
    assert pad_arr[:, :90].max() == 0
    assert pad_arr[:, -90:].max() == 0
    assert pad_arr[256, 256] == 180

    # GrayscaleToThreeChannelTensor replicates 3 identical channels prior to ImageNet norm
    raw_3ch = GrayscaleToThreeChannelTensor()(pad_only)
    assert tuple(raw_3ch.shape) == (3, 512, 512)
    assert np.allclose(raw_3ch[0].numpy(), raw_3ch[1].numpy())
    assert np.allclose(raw_3ch[0].numpy(), raw_3ch[2].numpy())

    # Full E1 transform applies ImageNet per-channel normalization
    transform = build_e1_transform(input_size=512)
    tensor = transform(img)
    assert tuple(tensor.shape) == (3, 512, 512)
    assert tensor[0, 0, 0].item() == pytest.approx(-0.485 / 0.229, abs=1e-4)
    assert tensor[1, 0, 0].item() == pytest.approx(-0.456 / 0.224, abs=1e-4)
    assert tensor[2, 0, 0].item() == pytest.approx(-0.406 / 0.225, abs=1e-4)


def test_dataset_rejects_case_level_csv_and_detects_leakage(tmp_path: Path) -> None:
    case_csv = SPLITS_DIR / "train_cases.csv"
    with pytest.raises(ValueError, match="Refusing case-level CSV"):
        load_and_validate_unique_split(case_csv, expected_split="train")

    # Verify zero overlap on actual unique-image splits
    tr = load_and_validate_unique_split(SPLITS_DIR / "train_unique_images.csv", "train")
    va = load_and_validate_unique_split(SPLITS_DIR / "val_unique_images.csv", "val")
    te = load_and_validate_unique_split(SPLITS_DIR / "test_unique_images.csv", "test")
    verify_zero_split_leakage({"train": tr, "val": va, "test": te})

    # Synthetic leakage check
    leaked = va.copy()
    leaked.loc[0, "participant_id"] = tr.loc[0, "participant_id"]
    with pytest.raises(AssertionError, match="Data leakage detected"):
        verify_zero_split_leakage({"train": tr, "val": leaked})

    # Missing file check (never silently skip)
    bad_csv = tmp_path / "bad_unique_images.csv"
    bad_df = va.head(2).copy()
    bad_df.loc[0, "jpeg_path"] = "data/raw/jpeg/nonexistent/0-000.jpg"
    bad_df.to_csv(bad_csv, index=False)
    with pytest.raises(FileNotFoundError, match="Missing 1 image files"):
        load_and_validate_unique_split(bad_csv, expected_split="val")


def test_densenet121_forward_and_gradcam_without_pretrained_download() -> None:
    import torch

    model = build_classifier(architecture="densenet121", pretrained=False, dropout_rate=0.2)
    total, trainable = count_parameters(model)
    assert total > 6_900_000
    assert total == trainable

    x = torch.randn(2, 3, 256, 256)
    logits = model(x)
    assert tuple(logits.shape) == (2, 1)

    cam = GradCAM(model=model, target_layer=model.target_cam_layer)
    try:
        heatmap, prob = cam.generate(x[:1])
    finally:
        cam.remove_hooks()

    assert heatmap.shape == (256, 256)
    assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0
    assert 0.0 <= prob <= 1.0


def test_metrics_and_threshold_selection() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    thr = select_validation_threshold(y_true, y_prob, strategy="youden_j")
    m = compute_binary_metrics(y_true, y_prob, threshold=thr)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["recall_sensitivity"] == pytest.approx(1.0)
    assert m["specificity"] == pytest.approx(1.0)


def test_real_dataset_single_item_decode_and_config_roundtrip(tmp_path: Path) -> None:
    cfg = E1ExperimentConfig()
    cfg_path = tmp_path / "cfg.yaml"
    cfg.save_yaml(cfg_path)
    loaded = E1ExperimentConfig.from_yaml(cfg_path)
    assert loaded.architecture == "densenet121"
    assert loaded.input_size == 512

    val_df = load_and_validate_unique_split(SPLITS_DIR / "val_unique_images.csv", "val").head(2)
    ds = CBISDDSMUniqueImageDataset(
        val_df,
        transform=build_e1_transform(input_size=512),
        cache_dir=None,
        return_metadata=True,
    )
    tensor, label, meta = ds[0]
    assert tuple(tensor.shape) == (3, 512, 512)
    assert float(label.item()) in {0.0, 1.0}
    assert meta["image_id"] == val_df.loc[0, "image_id"]
