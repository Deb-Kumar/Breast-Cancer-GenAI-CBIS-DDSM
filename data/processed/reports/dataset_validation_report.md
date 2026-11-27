# Phase 8 — Automated Dataset Validation Report

- **Overall Validation Status:** `PASSED` (`10 / 10` checks passed)

## 1. Automated Verification Matrix

| Check ID | Validation Rule | Passed | Observed Result | Expected Criterion |
|---|---|---|---|---|
| `CHK_01` | Unique case_id & raw CSV row preservation | **PASS** | `manifest=3568, unique_case_id=3568, raw=3568` | `manifest == unique_case_id == raw_csv_rows (3,568)` |
| `CHK_02` | Every accepted image path exists on disk | **PASS** | `unique_paths=3103, missing=0` | `missing == 0 and no null jpeg_path` |
| `CHK_03` | Every accepted image opens cleanly with Pillow verify() | **PASS** | `verified=3103/3103, errors=0` | `decode_failures == 0` |
| `CHK_04` | Every accepted image has valid dimensions, L mode, and non-mask/non-blank pixels | **PASS** | `invalid_dims=0, binary_or_blank_flags=0` | `invalid_dims == 0 and binary_or_blank_flags == 0` |
| `CHK_05` | Every accepted record has valid binary_label in {0, 1} | **PASS** | `case_labels=[0, 1], null_case=0` | `binary_label in {0, 1} with 0 nulls` |
| `CHK_06` | No unresolved image mapping silently accepted | **PASS** | `unresolved=0` | `unresolved == 0` |
| `CHK_07` | Zero participant_id and patient_id overlap across train/val/test | **PASS** | `participant_overlaps=0, patient_overlaps=0` | `overlaps == 0` |
| `CHK_08` | Zero duplicate SHA-256 image hashes cross train/val/test splits | **PASS** | `cross_split_sha_overlaps=0, unique_split_rows=3032` | `cross_split_sha_overlaps == 0` |
| `CHK_09` | Class distributions preserved and reported across train/val/test | **PASS** | `{0: {'test': 282, 'train': 1514, 'val': 315}, 1: {'test': 223, 'train': 1023, 'val': 211}}` | `All splits non-empty for both classes 0 and 1` |
| `CHK_10` | Deterministic reproducibility of leakage-controlled splits (seed=42) | **PASS** | `exact_match=True` | `exact_match == True` |

## 2. Final Verified Split Class Distributions

| Level | Split | Total | Class 0 (Benign) | Class 1 (Malignant) | Positive Rate |
|---|---|---:|---:|---:|---:|
| Case-level | `train` | 2,537 | 1,514 | 1,023 | 40.32% |
| Unique-Image | `train` | 2,137 | 1,192 | 945 | 44.22% |
| Case-level | `val` | 526 | 315 | 211 | 40.11% |
| Unique-Image | `val` | 454 | 255 | 199 | 43.83% |
| Case-level | `test` | 505 | 282 | 223 | 44.16% |
| Unique-Image | `test` | 441 | 238 | 203 | 46.03% |

- CSV validation report: `data/processed/reports/dataset_validation_report.csv`
