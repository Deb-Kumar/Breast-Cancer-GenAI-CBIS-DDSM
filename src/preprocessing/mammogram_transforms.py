"""Aspect-ratio-preserving mammogram preprocessing transforms & deterministic caching.

Design rules:
- Preserves mammogram aspect ratio via longest-side proportional scaling + symmetric zero padding.
- Preserves radiopaque film markers and scanner borders (no unvalidated cropping).
- Converts grayscale (`L`) mammograms into 3 identical channels (`RGB`) for pretrained backbones.
- Uses identical deterministic transforms for train, validation, and test (E1 real-only baseline).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


class LetterboxResizePad:
    """Resize a PIL image preserving aspect ratio and pad symmetrically to square target_size."""

    def __init__(self, target_size: int = 512, fill: int = 0) -> None:
        if target_size <= 0:
            raise ValueError(f"target_size must be positive, got {target_size}")
        self.target_size = int(target_size)
        self.fill = int(fill)

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = img if img.mode == "L" else img.convert("L")
        w, h = gray.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: {(w, h)}")
        if (w, h) == (self.target_size, self.target_size):
            return gray
        # Scale proportionally so longest side == target_size, then symmetrically zero-pad
        return ImageOps.pad(
            gray,
            size=(self.target_size, self.target_size),
            method=Image.Resampling.BILINEAR,
            color=self.fill,
            centering=(0.5, 0.5),
        )


class GrayscaleToThreeChannelTensor:
    """Convert a 2D grayscale PIL image to a float32 (3, H, W) tensor in [0.0, 1.0]."""

    def __call__(self, img: Image.Image):
        import torch

        gray = img if img.mode == "L" else img.convert("L")
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D grayscale array, got shape {arr.shape}")
        tensor = torch.from_numpy(arr).unsqueeze(0).repeat(3, 1, 1)
        return tensor


def build_e1_transform(
    input_size: int = 512,
    mean: list[float] | tuple[float, ...] = (0.485, 0.456, 0.406),
    std: list[float] | tuple[float, ...] = (0.229, 0.224, 0.225),
) -> Callable[[Image.Image], Any]:
    """Build identical deterministic E1 preprocessing pipeline for train, val, and test."""
    from torchvision import transforms

    return transforms.Compose(
        [
            LetterboxResizePad(target_size=input_size, fill=0),
            GrayscaleToThreeChannelTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def compute_train_only_pixel_stats(
    train_df: pd.DataFrame,
    project_root: Path,
    input_size: int = 512,
    cache_dir: Path | None = None,
) -> dict[str, list[float]]:
    """Compute pixel mean and std strictly across training images after letterbox resizing."""
    letterbox = LetterboxResizePad(target_size=input_size, fill=0)
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    total_pixels = 0

    for _, row in train_df.iterrows():
        src_path = resolve_cached_or_raw_path(
            image_id=str(row["image_id"]),
            raw_rel_path=str(row["jpeg_path"]),
            project_root=project_root,
            cache_dir=cache_dir,
        )
        with Image.open(src_path) as im:
            resized = letterbox(im) if src_path != (cache_dir / f"{row['image_id']}.png" if cache_dir else None) else im.convert("L")
            arr = np.asarray(resized, dtype=np.float64) / 255.0
        pixel_sum += float(arr.sum())
        pixel_sq_sum += float((arr * arr).sum())
        total_pixels += int(arr.size)

    mean_val = pixel_sum / total_pixels
    var_val = max(0.0, (pixel_sq_sum / total_pixels) - (mean_val * mean_val))
    std_val = float(np.sqrt(var_val))
    return {
        "mean": [round(mean_val, 6)] * 3,
        "std": [round(std_val, 6)] * 3,
        "n_images": int(len(train_df)),
    }


def resolve_cached_or_raw_path(
    image_id: str,
    raw_rel_path: str,
    project_root: Path,
    cache_dir: Path | None,
) -> Path:
    """Return cached PNG path if present, otherwise raw JPEG path."""
    if cache_dir is not None:
        cached = cache_dir / f"{image_id}.png"
        if cached.is_file():
            return cached
    return project_root / raw_rel_path


def _cache_one_image(
    image_id: str,
    raw_path: Path,
    dst_path: Path,
    target_size: int,
) -> tuple[str, bool, str | None]:
    """Deterministically letterbox-resize a single raw JPEG and save lossless PNG cache."""
    if not raw_path.is_file():
        return image_id, False, f"Missing raw image: {raw_path}"
    if dst_path.is_file():
        return image_id, True, None
    try:
        transform = LetterboxResizePad(target_size=target_size, fill=0)
        with Image.open(raw_path) as im:
            im.load()
            out = transform(im)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst_path, format="PNG", compress_level=1)
        return image_id, True, None
    except Exception as exc:  # pragma: no cover - defensive
        return image_id, False, str(exc)


def prepare_letterbox_cache(
    split_dfs: list[pd.DataFrame],
    project_root: Path,
    cache_dir: Path,
    target_size: int = 512,
    max_workers: int = 4,
) -> dict[str, int]:
    """Materialize deterministic per-image 512x512 lossless PNG cache under data/processed/.

    Purely per-image spatial resize (no dataset statistics used; zero leakage).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(split_dfs, ignore_index=True).drop_duplicates("image_id")
    tasks: list[tuple[str, Path, Path]] = []
    already_cached = 0
    for _, row in combined.iterrows():
        img_id = str(row["image_id"])
        raw_p = project_root / str(row["jpeg_path"])
        dst_p = cache_dir / f"{img_id}.png"
        if dst_p.is_file():
            already_cached += 1
        else:
            tasks.append((img_id, raw_p, dst_p))

    created = 0
    errors: list[str] = []
    if tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(_cache_one_image, img_id, raw_p, dst_p, target_size)
                for img_id, raw_p, dst_p in tasks
            ]
            for fut in as_completed(futures):
                img_id, ok, err = fut.result()
                if ok:
                    created += 1
                else:
                    errors.append(f"{img_id}: {err}")

    if errors:
        raise RuntimeError(
            f"Failed caching {len(errors)} images (refusing silent skip): {errors[:5]}"
        )
    return {"total": len(combined), "already_cached": already_cached, "created": created}
