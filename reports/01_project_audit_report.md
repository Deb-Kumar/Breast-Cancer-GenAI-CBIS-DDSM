# Phase 1 — Complete Project Audit Report

- **Audit Timestamp:** 2026-11-27T13:41:53
- **Project Root:** `D:\Breast-Cancer-GenAI`
- **Operating System:** Windows-11-10.0.26300-SP0
- **Python Version:** `3.14.6`

## 1. Python Environment & Dependencies

| Package | Installed Version |
|---|---|
| `pandas` | `3.0.5` |
| `numpy` | `2.4.6` |
| `pillow` | `12.3.0` |
| `scikit-learn` | `1.9.0` |
| `scipy` | `1.18.0` |
| `matplotlib` | `3.11.1` |
| `pytest` | `9.1.1` |

## 2. Raw Dataset Inventory (`data/raw/`)

- **JPEG Series Directories:** `6,774`
- **JPEG Image Files:** `10,237`

| Raw CSV File | Exists | Rows | Columns | Schema Note |
|---|---|---:|---:|---|
| `mass_case_description_train_set.csv` | True | 1,318 | 14 | `breast_density` (underscore); trailing `\n` in `ROI mask file path` |
| `mass_case_description_test_set.csv` | True | 378 | 14 | `breast_density` (underscore); trailing `\n` in `ROI mask file path` |
| `calc_case_description_train_set.csv` | True | 1,546 | 14 | `breast density` (space); trailing `\n` in `cropped image file path` |
| `calc_case_description_test_set.csv` | True | 326 | 14 | `breast density` (space); trailing `\n` in `cropped image file path` |
| `dicom_info.csv` | True | 10,237 | 38 | 566 rows missing `SeriesDescription`, `Laterality`, `StudyDate`, `StudyTime` |
| `meta.csv` | True | 6,775 | 9 | 6,775 series rows (1 series absent from `dicom_info.csv` and `jpeg/`) |

## 3. Existing Exploratory Scripts & Root Intermediate CSVs

All pre-existing user scripts and root-level CSVs were preserved untouched:

| File | Category | Size (bytes) | Syntax | Findings / Audit Notes |
|---|---|---:|---|---|
| `calc_test_exact_mapping.csv` | `root_intermediate_csv` | 2 | `n/a` | Empty 2-byte CSV produced by broken exact-path normalization in `verify_exact_dicom_mapping.py`. |
| `calc_test_image_verification.csv` | `root_intermediate_csv` | 49,398 | `n/a` |  |
| `calc_test_patient_image_types.csv` | `root_intermediate_csv` | 2,638 | `n/a` |  |
| `data/raw/csv/inspect_dataset.py` | `misplaced_exploratory_script` | 1,110 | `valid_syntax` | Exploratory script placed inside raw CSV folder; reads 4 case CSVs and prints shapes, pathology counts, and missingness. Misplaced inside data/raw/csv/. |
| `full_image_candidate_pairs.csv` | `root_intermediate_csv` | 236,522 | `n/a` | 320 rows pairing missing-SeriesDescription 8-bit ROI masks with cropped images (NOT full mammograms!). |
| `missing_description_image_dimensions.csv` | `root_intermediate_csv` | 92,805 | `n/a` |  |
| `src/check_dataset_integrity.py` | `legacy_exploratory_script` | 1,503 | `valid_syntax` | Checks full mammogram JPEGs from dicom_info.csv and tests 1 sample PatientID match. |
| `src/check_missing_patient_images.py` | `legacy_exploratory_script` | 1,276 | `valid_syntax` | Groups calc test patient metadata SeriesDescription counts; saves calc_test_patient_image_types.csv. |
| `src/inspect_image_types.py` | `legacy_exploratory_script` | 1,690 | `valid_syntax` | Saves missing_description_image_dimensions.csv; checks Pillow dimensions only. |
| `src/inspect_images.py` | `legacy_exploratory_script` | 733 | `valid_syntax` | Checks dicom_info.csv length, SeriesDescription distribution, and counts JPEG files. |
| `src/inspect_patient_records.py` | `legacy_exploratory_script` | 945 | `valid_syntax` | Prints dicom_info.csv rows for example patients P_00038 and P_00041. |
| `src/inspect_unmatched.py` | `legacy_exploratory_script` | 1,615 | `valid_syntax` | Checks calc test patients missing explicit full mammogram SeriesDescription. |
| `src/inspect_unmatched_metadata.py` | `legacy_exploratory_script` | 1,869 | `valid_syntax` | Inspects metadata rows for calc test patients lacking explicit full mammograms. |
| `src/verify_calc_test_images.py` | `legacy_exploratory_script` | 2,169 | `valid_syntax` | Matches calc test CSV folder UID to dicom_info and saves calc_test_image_verification.csv. |
| `src/verify_csv_mapping.py` | `legacy_exploratory_script` | 1,845 | `valid_syntax` | Maps cases ONLY by patient_id to any full mammogram of that patient; cannot verify exact case-to-image mapping. |
| `src/verify_csv_uid_mapping.py` | `legacy_exploratory_script` | 1,635 | `valid_syntax` | Matches folder UID from CSV image file path against dicom_info image_path folder UID. |
| `src/verify_exact_dicom_mapping.py` | `legacy_exploratory_script` | 2,552 | `valid_syntax` | Returns 0 exact matches because it splits on 'CBIS-DDSM/dicom/' and compares <CaseFolder>/<StudyUID>/<SeriesUID>/000000.dcm against <SeriesUID>/<1-xxx>.dcm. Writes empty 2-byte calc_test_exact_mapping.csv. |
| `src/verify_full_image_candidates.py` | `legacy_exploratory_script` | 1,563 | `valid_syntax` | Finds missing-description rows sharing folder UID with cropped images; actually finds 320 ROI mask pairs (8-bit masks), NOT full mammograms! Saves full_image_candidate_pairs.csv (misleading filename). |

## 4. Key Structural Risks & Discrepancies Found in Existing Code

1. **Zero-match bug in `src/verify_exact_dicom_mapping.py`:** Assumes `image file path` shares the `CBIS-DDSM/dicom/<SeriesUID>/<file>.dcm` format of `dicom_info.csv['file_path']`. In reality, case CSV paths use `<CaseFolder>/<StudyUID>/<SeriesUID>/000000.dcm`, whereas `dicom_info.csv` uses `CBIS-DDSM/dicom/<SeriesUID>/<1-xxx|2-xxx>.dcm`.
2. **Misleading candidate pairing in `src/verify_full_image_candidates.py`:** Saves `full_image_candidate_pairs.csv`, naming missing-description images inside cropped-image folders as 'full image candidates'. Those 320 records are **8-bit ROI mask images** sharing a SeriesInstanceUID folder with `cropped images`.
3. **Schema inconsistency across case CSVs:** Mass CSVs name density `breast_density`, whereas Calc CSVs name it `breast density`.
4. **Embedded trailing newlines in raw CSVs:** `ROI mask file path` in both mass CSVs and `cropped image file path` in both calc CSVs contain trailing `\n` characters inside CSV quoted fields.
5. **Misplaced script in raw data:** `data/raw/csv/inspect_dataset.py` sits inside the raw data directory. Left untouched per non-destructive policy and superseded by `src/audit/`.
6. **Missing dependency notice:** `pydicom` is not required because raw images are already decoded to JPEG, and `torch`/`torchvision` are not installed yet (acceptable for Phase 1–8 dataset audit/preparation; `scikit-learn`, `pandas`, `numpy`, `pillow`, `scipy`, `matplotlib` are installed).

- Machine-readable inventory saved to: `data/processed/reports/project_audit_inventory.csv`
