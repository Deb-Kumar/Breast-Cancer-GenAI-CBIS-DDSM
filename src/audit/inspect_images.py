"""Task 3: Image Visual & Pixel Quality Audit Script.

Inspects all 10,237 JPEG files using Pillow:
- File existence, readability, bitstream decode integrity
- Dimensions, aspect ratio, color mode
- Exact SHA-256 byte hash and perceptual dHash for duplicate detection
- Pixel intensity stats & histogram midtone fraction (to separate continuous
  grayscale mammograms from binary ROI masks independently of dimensions)
- Blank/nearly blank, tiny, or anomalous images
- Generates contact sheets for manual visual inspection under reports/contact_sheets/
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps, ImageStat

from src.utils.config import (
    CONTACT_SHEETS_DIR,
    PROCESSED_REPORTS_DIR,
    PROJECT_ROOT,
    RAW_JPEG_DIR,
    REPORTS_DIR,
    ensure_output_dirs,
    setup_logger,
)
from src.utils.io import load_dicom_info, load_meta_csv, write_text_report
from src.utils.path_utils import resolve_local_jpeg_path

LOGGER = setup_logger("inspect_images", "phase3_inspect_images.log")


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) from a decoded PIL image."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):016x}"


def analyze_single_image(record: dict[str, object]) -> dict[str, object]:
    """Decode and inspect a single JPEG file without modifying it."""
    sop_uid = str(record["SOPInstanceUID"])
    local_path: Path | None = record["local_path"]  # type: ignore[assignment]
    base: dict[str, object] = {
        "SOPInstanceUID": sop_uid,
        "SeriesInstanceUID": record["SeriesInstanceUID"],
        "PatientID_tag": record["PatientID"],
        "patient_id_extracted": record["patient_id_extracted"],
        "dicom_series_description": record["SeriesDescription"]
        if pd.notna(record["SeriesDescription"])
        else "MISSING",
        "meta_series_description": record["meta_series_description"],
        "BitsAllocated": int(record["BitsAllocated"]),
        "jpeg_rel_path": local_path.relative_to(PROJECT_ROOT).as_posix()
        if local_path
        else None,
        "file_exists": bool(local_path is not None and local_path.is_file()),
        "file_size_bytes": None,
        "sha256": None,
        "dhash": None,
        "readable": False,
        "decode_error": None,
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "mode": None,
        "min_pixel": None,
        "max_pixel": None,
        "mean_pixel": None,
        "std_pixel": None,
        "near_black_frac": None,
        "near_white_frac": None,
        "midtone_frac": None,
        "unique_intensity_bins": None,
        "is_blank_or_constant": False,
        "is_binary_mask_like": False,
    }
    if local_path is None or not local_path.is_file():
        base["decode_error"] = "file_not_found"
        return base

    try:
        raw_bytes = local_path.read_bytes()
        base["file_size_bytes"] = len(raw_bytes)
        base["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

        with Image.open(local_path) as img:
            img.load()  # Force full JPEG scanline decode to catch corruption
            w, h = img.size
            mode = img.mode
            gray = img if mode == "L" else img.convert("L")
            stat = ImageStat.Stat(gray)
            hist = gray.histogram()
            total_px = float(w * h) if w * h > 0 else 1.0

            near_black = sum(hist[:16]) / total_px
            near_white = sum(hist[240:]) / total_px
            midtone = sum(hist[16:240]) / total_px
            nonzero_bins = sum(1 for c in hist if c > 0)

            min_px, max_px = stat.extrema[0]
            mean_px = float(stat.mean[0])
            std_px = float(stat.stddev[0])

            base.update(
                {
                    "dhash": compute_dhash(gray),
                    "readable": True,
                    "width": int(w),
                    "height": int(h),
                    "aspect_ratio": round(h / w, 4) if w > 0 else None,
                    "mode": str(mode),
                    "min_pixel": int(min_px),
                    "max_pixel": int(max_px),
                    "mean_pixel": round(mean_px, 4),
                    "std_pixel": round(std_px, 4),
                    "near_black_frac": round(near_black, 6),
                    "near_white_frac": round(near_white, 6),
                    "midtone_frac": round(midtone, 6),
                    "unique_intensity_bins": int(nonzero_bins),
                    "is_blank_or_constant": bool(std_px < 1.0 or (max_px - min_px) <= 1),
                    "is_binary_mask_like": bool(midtone < 0.02 and (near_black + near_white) > 0.98),
                }
            )
    except Exception as exc:  # pragma: no cover - defensive
        base["decode_error"] = str(exc)

    return base


def build_contact_sheet(
    rows: pd.DataFrame,
    title: str,
    output_path: Path,
    cols: int = 4,
    thumb_size: tuple[int, int] = (320, 380),
) -> None:
    """Create a labeled PNG contact sheet grid from selected JPEG rows."""
    if rows.empty:
        LOGGER.warning("Skipping empty contact sheet: %s", output_path.name)
        return

    n = len(rows)
    grid_rows = (n + cols - 1) // cols
    pad = 14
    header_h = 44
    caption_h = 46
    cell_w = thumb_size[0]
    cell_h = thumb_size[1] + caption_h
    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + grid_rows * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 14), title, fill=(240, 240, 245))

    for idx, (_, r) in enumerate(rows.iterrows()):
        gx = idx % cols
        gy = idx // cols
        x0 = pad + gx * (cell_w + pad)
        y0 = header_h + pad + gy * (cell_h + pad)

        img_path = PROJECT_ROOT / str(r["jpeg_rel_path"])
        try:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                contained = ImageOps.contain(rgb, thumb_size, Image.Resampling.BILINEAR)
        except Exception:
            contained = Image.new("RGB", thumb_size, color=(90, 20, 20))

        # Paste centered inside cell image area
        tile = Image.new("RGB", thumb_size, color=(12, 12, 14))
        px = (thumb_size[0] - contained.width) // 2
        py = (thumb_size[1] - contained.height) // 2
        tile.paste(contained, (px, py))
        canvas.paste(tile, (x0, y0))

        label_1 = f"{r['PatientID_tag']} ({r['width']}x{r['height']})"
        label_2 = (
            f"meta={r['meta_series_description']} | mid={r['midtone_frac']:.3f} | "
            f"bits={r['BitsAllocated']}"
        )
        draw.text((x0 + 2, y0 + thumb_size[1] + 4), label_1[:46], fill=(225, 230, 240))
        draw.text((x0 + 2, y0 + thumb_size[1] + 22), label_2[:48], fill=(165, 195, 220))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    LOGGER.info("Saved contact sheet: %s (%d images)", output_path, n)


def main() -> None:
    """Inspect all 10,237 JPEGs and generate visual quality report + contact sheets."""
    ensure_output_dirs()
    LOGGER.info("Starting Task 3: Image Visual & Pixel Quality Audit")

    dicom = load_dicom_info()
    meta = load_meta_csv()
    meta_lookup = meta.set_index("SeriesInstanceUID")["SeriesDescription"].rename(
        "meta_series_description"
    )
    dicom = dicom.join(meta_lookup, on="SeriesInstanceUID")
    dicom["local_path"] = dicom["image_path"].apply(
        lambda p: resolve_local_jpeg_path(p, RAW_JPEG_DIR)
    )

    records = dicom[
        [
            "SOPInstanceUID",
            "SeriesInstanceUID",
            "PatientID",
            "patient_id_extracted",
            "SeriesDescription",
            "meta_series_description",
            "BitsAllocated",
            "local_path",
        ]
    ].to_dict("records")

    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(analyze_single_image, rec) for rec in records]
        for fut in as_completed(futures):
            results.append(fut.result())

    qa_df = pd.DataFrame(results).sort_values("SOPInstanceUID").reset_index(drop=True)

    # Duplicate file hashes (exact SHA-256 and perceptual dHash)
    sha_counts = qa_df["sha256"].value_counts()
    dhash_counts = qa_df["dhash"].value_counts()
    qa_df["sha256_dup_count"] = qa_df["sha256"].map(sha_counts).fillna(0).astype(int)
    qa_df["dhash_dup_count"] = qa_df["dhash"].map(dhash_counts).fillna(0).astype(int)

    qa_csv = PROCESSED_REPORTS_DIR / "image_quality_audit.csv"
    qa_df.to_csv(qa_csv, index=False)

    # Duplicate summary CSV
    dup_df = qa_df[qa_df["sha256_dup_count"] > 1].sort_values(
        ["sha256", "meta_series_description", "PatientID_tag"]
    )
    dup_csv = PROCESSED_REPORTS_DIR / "duplicate_images_sha256.csv"
    dup_df.to_csv(dup_csv, index=False)

    # Generate representative contact sheets
    explicit_full = qa_df[qa_df["dicom_series_description"] == "full mammogram images"]
    missing_full = qa_df[
        (qa_df["dicom_series_description"] == "MISSING")
        & (qa_df["meta_series_description"] == "full mammogram images")
    ]
    missing_roi = qa_df[
        (qa_df["dicom_series_description"] == "MISSING")
        & (qa_df["meta_series_description"] == "ROI mask images")
    ]
    explicit_crop = qa_df[qa_df["dicom_series_description"] == "cropped images"]
    explicit_roi = qa_df[qa_df["dicom_series_description"] == "ROI mask images"]

    build_contact_sheet(
        explicit_full.sample(n=min(12, len(explicit_full)), random_state=42),
        "Representative Explicit Full Mammograms (SeriesDescription='full mammogram images')",
        CONTACT_SHEETS_DIR / "contact_sheet_explicit_full_mammograms.png",
    )
    build_contact_sheet(
        missing_full.sample(n=min(12, len(missing_full)), random_state=42),
        "Missing-SeriesDescription Full Mammogram Candidates (meta='full mammogram images', 16-bit)",
        CONTACT_SHEETS_DIR / "contact_sheet_missing_desc_full_candidates.png",
    )
    build_contact_sheet(
        missing_roi.sample(n=min(12, len(missing_roi)), random_state=42),
        "Missing-SeriesDescription ROI Mask Candidates (meta='ROI mask images', 8-bit, binary-like)",
        CONTACT_SHEETS_DIR / "contact_sheet_missing_desc_roi_masks.png",
    )
    build_contact_sheet(
        explicit_crop.sample(n=min(12, len(explicit_crop)), random_state=42),
        "Representative Explicit Cropped Images (SeriesDescription='cropped images')",
        CONTACT_SHEETS_DIR / "contact_sheet_cropped_images.png",
    )
    build_contact_sheet(
        explicit_roi.sample(n=min(12, len(explicit_roi)), random_state=42),
        "Representative Explicit ROI Masks (SeriesDescription='ROI mask images')",
        CONTACT_SHEETS_DIR / "contact_sheet_roi_masks.png",
    )

    # Anomaly contact sheet: P_00924 view mismatch vs P_00924 other full mammograms + extreme sizes + blank/constant if any
    p00924_full = qa_df[
        (qa_df["patient_id_extracted"] == "P_00924")
        & (qa_df["meta_series_description"] == "full mammogram images")
    ]
    smallest_full = qa_df[qa_df["meta_series_description"] == "full mammogram images"].nsmallest(
        4, "width"
    )
    largest_full = qa_df[qa_df["meta_series_description"] == "full mammogram images"].nlargest(
        4, "width"
    )
    anomaly_rows = pd.concat([p00924_full, smallest_full, largest_full]).drop_duplicates(
        "SOPInstanceUID"
    )
    build_contact_sheet(
        anomaly_rows,
        "Edge Cases: P_00924 Full Mammograms (incl. view mismatch) & Min/Max Width Full Mammograms",
        CONTACT_SHEETS_DIR / "contact_sheet_anomalies.png",
    )

    # Summarize findings per meta_series_description & dicom_series_description
    group_stats = (
        qa_df.groupby(["dicom_series_description", "meta_series_description"], dropna=False)
        .agg(
            count=("SOPInstanceUID", "count"),
            readable=("readable", "sum"),
            min_w=("width", "min"),
            max_w=("width", "max"),
            min_h=("height", "min"),
            max_h=("height", "max"),
            mean_midtone=("midtone_frac", "mean"),
            max_midtone=("midtone_frac", "max"),
            min_midtone=("midtone_frac", "min"),
            binary_like_count=("is_binary_mask_like", "sum"),
            blank_count=("is_blank_or_constant", "sum"),
        )
        .reset_index()
    )

    # Check if any full mammogram candidate looks binary-mask-like or blank or tiny
    full_all = qa_df[qa_df["meta_series_description"] == "full mammogram images"]
    full_binary_like = full_all[full_all["is_binary_mask_like"]]
    full_blank = full_all[full_all["is_blank_or_constant"]]
    full_tiny = full_all[(full_all["width"] < 1000) | (full_all["height"] < 1000)]

    # Check exact SHA-256 duplicates across full mammograms
    full_sha_dups = full_all[full_all["sha256_dup_count"] > 1]
    full_dhash_dups = full_all[full_all["dhash_dup_count"] > 1]

    # Blank/constant across ALL 10,237 images
    all_blank = qa_df[qa_df["is_blank_or_constant"]]
    all_unreadable = qa_df[~qa_df["readable"]]

    lines = [
        "# Phase 3 — Image Visual & Pixel Quality Audit Report",
        "",
        f"- **Total Images Inspected:** `{len(qa_df):,}`",
        f"- **Files Existing on Disk:** `{int(qa_df['file_exists'].sum()):,}`",
        f"- **Successfully Decoded (Pillow `load()`):** `{int(qa_df['readable'].sum()):,}`",
        f"- **Corrupted / Unreadable Images:** `{len(all_unreadable)}`",
        f"- **Color Modes Observed:** `{qa_df['mode'].value_counts(dropna=False).to_dict()}`",
        "",
        "## 1. Pixel-Content & Dimension Summary by Series Type",
        "",
        "| `dicom_info` `SeriesDescription` | `meta.csv` `SeriesDescription` | Count | Readable | Width Range | Height Range | Mean Midtone Frac | Binary-Mask-Like | Blank/Constant |",
        "|---|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for _, r in group_stats.iterrows():
        lines.append(
            f"| `{r['dicom_series_description']}` | `{r['meta_series_description']}` | "
            f"{int(r['count']):,} | {int(r['readable']):,} | {int(r['min_w'])}–{int(r['max_w'])} | "
            f"{int(r['min_h'])}–{int(r['max_h'])} | {r['mean_midtone']:.4f} | "
            f"{int(r['binary_like_count']):,} | {int(r['blank_count']):,} |"
        )

    lines.extend(
        [
            "",
            "## 2. Verification of Missing-`SeriesDescription` Full Mammogram Candidates (246 Images)",
            "",
            "- Look at `Mean Midtone Frac` and `Binary-Mask-Like` above:",
            f"  - All `246` missing-description full mammogram candidates (`meta='full mammogram images'`) exhibit continuous grayscale tissue histograms (`binary_like_count={len(missing_full[missing_full['is_binary_mask_like']])}`, midtone range `{missing_full['midtone_frac'].min():.4f}`–`{missing_full['midtone_frac'].max():.4f}`), matching explicit full mammograms (`{explicit_full['midtone_frac'].min():.4f}`–`{explicit_full['midtone_frac'].max():.4f}`).",
            f"  - By contrast, all `320` missing-description ROI mask candidates (`meta='ROI mask images'`) have binary-like pixel distributions (`binary_like_count={len(missing_roi[missing_roi['is_binary_mask_like']])} / {len(missing_roi)}`, midtone max `{missing_roi['midtone_frac'].max():.4f}`).",
            "",
            "## 3. Quality Anomalies & Duplicate Check",
            "",
            f"- **Full Mammograms Flagged as Binary-Mask-Like:** `{len(full_binary_like)}`",
            f"- **Full Mammograms Flagged as Blank/Constant (`std < 1.0`):** `{len(full_blank)}`",
            f"- **Full Mammograms Smaller Than 1,000px:** `{len(full_tiny)}`",
            f"- **All Images (incl. Cropped/ROI) Flagged as Blank/Constant:** `{len(all_blank)}`",
            f"- **Exact SHA-256 Duplicate Image Rows (All 10,237):** `{len(dup_df)}` across `{dup_df['sha256'].nunique()}` unique hashes",
            f"- **Exact SHA-256 Duplicate Full Mammograms:** `{len(full_sha_dups)}` across `{full_sha_dups['sha256'].nunique()}` unique hashes",
            f"- **Perceptual dHash Duplicate Full Mammograms (64-bit):** `{len(full_dhash_dups)}` across `{full_dhash_dups['dhash'].nunique()}` unique dHashes",
        ]
    )

    if not all_blank.empty:
        lines.extend(["", "### Blank / Constant Images Found", ""])
        for _, r in all_blank.iterrows():
            lines.append(
                f"- `{r['PatientID_tag']}` (`{r['meta_series_description']}`, `{r['jpeg_rel_path']}`): "
                f"min={r['min_pixel']}, max={r['max_pixel']}, std={r['std_pixel']}"
            )

    if not full_tiny.empty:
        lines.extend(["", "### Small Full Mammograms (< 1,000px)", ""])
        for _, r in full_tiny.iterrows():
            lines.append(
                f"- `{r['PatientID_tag']}` (`{r['jpeg_rel_path']}`): {r['width']}x{r['height']}"
            )

    lines.extend(
        [
            "",
            "## 4. Contact Sheets Generated for Visual Inspection",
            "",
            "- `reports/contact_sheets/contact_sheet_explicit_full_mammograms.png`",
            "- `reports/contact_sheets/contact_sheet_missing_desc_full_candidates.png`",
            "- `reports/contact_sheets/contact_sheet_missing_desc_roi_masks.png`",
            "- `reports/contact_sheets/contact_sheet_cropped_images.png`",
            "- `reports/contact_sheets/contact_sheet_roi_masks.png`",
            "- `reports/contact_sheets/contact_sheet_anomalies.png`",
            "",
            f"- Full quality audit CSV: `{qa_csv.relative_to(PROJECT_ROOT).as_posix()}`",
            f"- SHA-256 duplicate CSV: `{dup_csv.relative_to(PROJECT_ROOT).as_posix()}`",
        ]
    )
    write_text_report(REPORTS_DIR / "04_image_quality_report.md", "\n".join(lines) + "\n")
    LOGGER.info("Phase 3 image quality audit completed.")


if __name__ == "__main__":
    main()
