# Phase 3 — Image Visual & Pixel Quality Audit Report

- **Total Images Inspected:** `10,237`
- **Files Existing on Disk:** `10,237`
- **Successfully Decoded (Pillow `load()`):** `10,237`
- **Corrupted / Unreadable Images:** `0`
- **Color Modes Observed:** `{'L': 10237}`

## 1. Pixel-Content & Dimension Summary by Series Type

| `dicom_info` `SeriesDescription` | `meta.csv` `SeriesDescription` | Count | Readable | Width Range | Height Range | Mean Midtone Frac | Binary-Mask-Like | Blank/Constant |
|---|---|---:|---:|---|---|---:|---:|---:|
| `MISSING` | `ROI mask images` | 320 | 320 | 1801–4966 | 3880–6871 | 0.0000 | 320 | 0 |
| `MISSING` | `full mammogram images` | 246 | 246 | 1801–4966 | 3944–6871 | 0.4211 | 0 | 0 |
| `ROI mask images` | `ROI mask images` | 3,244 | 3,244 | 1531–5431 | 3256–7111 | 0.0000 | 3,244 | 0 |
| `ROI mask images` | `cropped images` | 3 | 3 | 1846–2761 | 4006–5491 | 0.0000 | 3 | 0 |
| `cropped images` | `ROI mask images` | 3,460 | 3,460 | 68–2893 | 73–3841 | 0.9805 | 0 | 0 |
| `cropped images` | `cropped images` | 107 | 107 | 215–1065 | 189–1129 | 0.9900 | 0 | 0 |
| `full mammogram images` | `full mammogram images` | 2,857 | 2,857 | 1531–5431 | 3256–7111 | 0.4336 | 0 | 0 |

## 2. Verification of Missing-`SeriesDescription` Full Mammogram Candidates (246 Images)

- Look at `Mean Midtone Frac` and `Binary-Mask-Like` above:
  - All `246` missing-description full mammogram candidates (`meta='full mammogram images'`) exhibit continuous grayscale tissue histograms (`binary_like_count=0`, midtone range `0.1247`–`0.6981`), matching explicit full mammograms (`0.1034`–`0.8232`).
  - By contrast, all `320` missing-description ROI mask candidates (`meta='ROI mask images'`) have binary-like pixel distributions (`binary_like_count=320 / 320`, midtone max `0.0000`).

## 3. Quality Anomalies & Duplicate Check

- **Full Mammograms Flagged as Binary-Mask-Like:** `0`
- **Full Mammograms Flagged as Blank/Constant (`std < 1.0`):** `0`
- **Full Mammograms Smaller Than 1,000px:** `0`
- **All Images (incl. Cropped/ROI) Flagged as Blank/Constant:** `0`
- **Exact SHA-256 Duplicate Image Rows (All 10,237):** `142` across `71` unique hashes
- **Exact SHA-256 Duplicate Full Mammograms:** `142` across `71` unique hashes
- **Perceptual dHash Duplicate Full Mammograms (64-bit):** `247` across `124` unique dHashes

## 4. Contact Sheets Generated for Visual Inspection

- `reports/contact_sheets/contact_sheet_explicit_full_mammograms.png`
- `reports/contact_sheets/contact_sheet_missing_desc_full_candidates.png`
- `reports/contact_sheets/contact_sheet_missing_desc_roi_masks.png`
- `reports/contact_sheets/contact_sheet_cropped_images.png`
- `reports/contact_sheets/contact_sheet_roi_masks.png`
- `reports/contact_sheets/contact_sheet_anomalies.png`

- Full quality audit CSV: `data/processed/reports/image_quality_audit.csv`
- SHA-256 duplicate CSV: `data/processed/reports/duplicate_images_sha256.csv`
