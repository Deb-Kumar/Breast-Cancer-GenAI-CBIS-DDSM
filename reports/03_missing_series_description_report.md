# Phase 2C — Missing `SeriesDescription` Investigation Report

- **Total `dicom_info.csv` Records Missing `SeriesDescription`:** `566`
- **All 566 records** also lack `Laterality`, `StudyDate`, and `StudyTime` in `dicom_info.csv`, have `.dcm` appended to `PatientID`, and fall exclusively within `calc_case_description_test_set.csv`.

## 1. Multi-Factor Classification Breakdown (Never Dimensions Alone)

| Classified Type | `BitsAllocated` | Folder File Count | `meta.csv` `SeriesDescription` | `dicom_info` Records |
|---|---:|---:|---|---:|
| `full_mammogram` | 16 | 1 | `full mammogram images` | 246 |
| `roi_mask` | 8 | 2 | `ROI mask images` | 320 |

## 2. Critical Finding: Why Dimensions Alone Would Fail

- Both the **246 full mammogram** records and the **320 ROI mask** records in the 566 missing-description group have large full-mammogram dimensions (e.g., 2,288x4,752 up to 4,891x6,631 pixels).
- Relying on dimensions alone (as earlier `inspect_image_types.py` / `verify_full_image_candidates.py` explored) would falsely classify 320 binary ROI mask images as full mammograms.
- Combining **6 independent signals** cleanly separates them with zero ambiguity:
  1. `SeriesInstanceUID` & `StudyInstanceUID` match (`image file path` vs `ROI mask file path`).
  2. `meta.csv` `SeriesDescription` (`full mammogram images` for 246; `ROI mask images` for 320).
  3. `BitsAllocated` / `BitsStored` (`16-bit` for all 246 full mammograms; `8-bit` with `LargestImagePixelValue=255` for all 320 ROI masks).
  4. Folder cardinality & paired partner (`1` file for full mammograms; `2` files paired with explicit `cropped images` for all 320 ROI masks).
  5. `PatientID` tag pattern (`P_xxxxx_SIDE_VIEW.dcm` vs `P_xxxxx_SIDE_VIEW_k.dcm`).
  6. Pixel histogram & visual inspection in Phase 3 (continuous grayscale vs sparse binary mask).

- Detailed audit CSV: `data/processed/reports/missing_series_description_audit.csv`
