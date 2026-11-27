"""Leakage-controlled CBIS-DDSM full-mammogram PyTorch Dataset & DataLoader builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from src.config.e1_config import E1ExperimentConfig
from src.preprocessing.mammogram_transforms import (
    build_e1_transform,
    resolve_cached_or_raw_path,
)
from src.utils.config import PROJECT_ROOT

REQUIRED_UNIQUE_IMAGE_COLUMNS: tuple[str, ...] = (
    "image_id",
    "jpeg_sha256",
    "patient_id",
    "participant_id",
    "jpeg_path",
    "image_width",
    "image_height",
    "image_binary_label",
    "verified_image_type",
    "split",
    "image_view",
    "laterality",
    "dataset_types",
    "has_mixed_binary_labels",
)


def load_and_validate_unique_split(
    csv_path: Path,
    expected_split: str,
    project_root: Path = PROJECT_ROOT,
    verify_decode_all: bool = False,
) -> pd.DataFrame:
    """Load a unique-image split CSV and strictly enforce schema, label, and image checks.

    Explicitly refuses case-level CSVs or any invalid/missing records (never silently skips).
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV does not exist: {csv_path}")

    if "cases" in csv_path.name.lower() and "unique_images" not in csv_path.name.lower():
        raise ValueError(
            f"Refusing case-level CSV '{csv_path.name}' for full-mammogram classification. "
            "Use '*_unique_images.csv' only."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in REQUIRED_UNIQUE_IMAGE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Split CSV '{csv_path.name}' is missing required unique-image columns: {missing_cols}"
        )

    if "case_id" in df.columns:
        raise ValueError(
            f"Split CSV '{csv_path.name}' appears to be abnormality/case-level (`case_id` present)."
        )

    if df.empty:
        raise ValueError(f"Split CSV '{csv_path.name}' is empty.")

    actual_splits = set(df["split"].astype(str).unique())
    if actual_splits != {expected_split}:
        raise ValueError(
            f"Split CSV '{csv_path.name}' expected split='{expected_split}', found {actual_splits}"
        )

    if df["image_id"].nunique() != len(df) or df["jpeg_sha256"].nunique() != len(df):
        raise ValueError(f"Duplicate image_id or jpeg_sha256 detected in '{csv_path.name}'")

    if (df["verified_image_type"] != "full_mammogram").any():
        bad = df[df["verified_image_type"] != "full_mammogram"]["image_id"].tolist()
        raise ValueError(f"Non-full-mammogram records found in '{csv_path.name}': {bad[:5]}")

    if df["image_binary_label"].isna().any():
        raise ValueError(f"Null image_binary_label values in '{csv_path.name}'")

    valid_labels = set(df["image_binary_label"].astype(int).unique())
    if not valid_labels <= {0, 1}:
        raise ValueError(f"Invalid binary labels {valid_labels} in '{csv_path.name}'")

    if (df["image_width"] <= 0).any() or (df["image_height"] <= 0).any():
        raise ValueError(f"Non-positive image dimensions in '{csv_path.name}'")

    # Verify all image paths exist on disk (never silently skip)
    missing_files: list[str] = []
    for rel_path in df["jpeg_path"].astype(str):
        full_p = project_root / rel_path
        if not full_p.is_file():
            missing_files.append(rel_path)
    if missing_files:
        raise FileNotFoundError(
            f"Missing {len(missing_files)} image files in '{csv_path.name}': {missing_files[:5]}"
        )

    if verify_decode_all:
        bad_decode: list[str] = []
        for rel_path in df["jpeg_path"].astype(str):
            full_p = project_root / rel_path
            try:
                with Image.open(full_p) as im:
                    im.verify()
            except Exception as exc:
                bad_decode.append(f"{rel_path}: {exc}")
        if bad_decode:
            raise RuntimeError(
                f"Corrupted/unreadable images in '{csv_path.name}': {bad_decode[:5]}"
            )

    return df.reset_index(drop=True)


def verify_zero_split_leakage(split_frames: dict[str, pd.DataFrame]) -> None:
    """Assert zero participant_id, patient_id, and jpeg_sha256 overlap across splits."""
    names = list(split_frames.keys())
    for col in ("participant_id", "patient_id", "jpeg_sha256", "image_id"):
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                s_a = set(split_frames[names[i]][col].astype(str))
                s_b = set(split_frames[names[j]][col].astype(str))
                overlap = s_a & s_b
                if overlap:
                    raise AssertionError(
                        f"Data leakage detected between '{names[i]}' and '{names[j]}' "
                        f"on '{col}': {len(overlap)} overlapping IDs (sample={sorted(overlap)[:5]})"
                    )


class CBISDDSMUniqueImageDataset(Dataset):
    """PyTorch Dataset yielding preprocessed full mammograms, binary labels, and metadata."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Callable[[Image.Image], torch.Tensor],
        project_root: Path = PROJECT_ROOT,
        cache_dir: Path | None = None,
        return_metadata: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.project_root = project_root
        self.cache_dir = cache_dir
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        row = self.df.iloc[idx]
        image_id = str(row["image_id"])
        raw_rel = str(row["jpeg_path"])
        img_path = resolve_cached_or_raw_path(
            image_id=image_id,
            raw_rel_path=raw_rel,
            project_root=self.project_root,
            cache_dir=self.cache_dir,
        )
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found at {img_path} (image_id={image_id})")

        try:
            with Image.open(img_path) as im:
                im.load()
                gray = im.convert("L")
                tensor = self.transform(gray)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to decode image '{img_path}' (image_id={image_id}): {exc}"
            ) from exc

        label = torch.tensor(float(row["image_binary_label"]), dtype=torch.float32)
        if not self.return_metadata:
            return tensor, label

        meta = {
            "image_id": image_id,
            "patient_id": str(row["patient_id"]),
            "participant_id": str(row["participant_id"]),
            "jpeg_path": raw_rel,
            "image_view": str(row["image_view"]),
            "laterality": str(row["laterality"]),
            "dataset_types": str(row["dataset_types"]),
            "breast_density": int(row["breast_density"]),
            "has_mixed_binary_labels": bool(row["has_mixed_binary_labels"]),
        }
        return tensor, label, meta


def build_e1_datasets_and_loaders(
    config: E1ExperimentConfig,
    include_test: bool = False,
    verify_decode_all: bool = False,
    return_metadata_on_eval: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, CBISDDSMUniqueImageDataset], dict[str, DataLoader]]:
    """Validate splits, build deterministic transforms, and return datasets & dataloaders.

    Note: `include_test=False` keeps the independent real test set untouched during
    training and threshold selection.
    """
    train_df = load_and_validate_unique_split(
        config.resolve_path(config.train_split_path),
        expected_split="train",
        verify_decode_all=verify_decode_all,
    )
    val_df = load_and_validate_unique_split(
        config.resolve_path(config.val_split_path),
        expected_split="val",
        verify_decode_all=verify_decode_all,
    )
    frames: dict[str, pd.DataFrame] = {"train": train_df, "val": val_df}

    if include_test:
        test_df = load_and_validate_unique_split(
            config.resolve_path(config.test_split_path),
            expected_split="test",
            verify_decode_all=verify_decode_all,
        )
        frames["test"] = test_df

    verify_zero_split_leakage(frames)

    cache_dir = (
        config.resolve_path(config.cache_dir) if config.use_letterbox_cache else None
    )
    transform = build_e1_transform(
        input_size=config.input_size,
        mean=config.mean,
        std=config.std,
    )

    datasets: dict[str, CBISDDSMUniqueImageDataset] = {
        "train": CBISDDSMUniqueImageDataset(
            train_df,
            transform=transform,
            cache_dir=cache_dir,
            return_metadata=False,
        ),
        "val": CBISDDSMUniqueImageDataset(
            val_df,
            transform=transform,
            cache_dir=cache_dir,
            return_metadata=return_metadata_on_eval,
        ),
    }
    if include_test:
        datasets["test"] = CBISDDSMUniqueImageDataset(
            frames["test"],
            transform=transform,
            cache_dir=cache_dir,
            return_metadata=return_metadata_on_eval,
        )

    loaders: dict[str, DataLoader] = {
        "train": DataLoader(
            datasets["train"],
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            drop_last=False,
        ),
    }
    if include_test:
        loaders["test"] = DataLoader(
            datasets["test"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            drop_last=False,
        )

    return frames, datasets, loaders
