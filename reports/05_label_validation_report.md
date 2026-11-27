# Phase 4 — Pathology Label Validation Report

## 1. Raw Pathology Integrity Checks

- **Total Case Records Checked:** `3,568`
- **Missing `pathology` Values:** `0`
- **Leading/Trailing Whitespace Anomalies:** `0`
- **Unexpected Pathology Strings:** `[]`
- **Unmapped `binary_label` Records:** `0`

### Unique Raw `pathology` Counts

- `MALIGNANT`: `1,457`
- `BENIGN`: `1,429`
- `BENIGN_WITHOUT_CALLBACK`: `682`

## 2. Binary Mapping Specification & Justification

| Original `pathology` | `binary_label` | Clinical / Research Rationale |
|---|---:|---|
| `MALIGNANT` | `1` | Biopsy-confirmed malignant breast lesion (positive class). |
| `BENIGN` | `0` | Biopsy/workup-confirmed benign lesion after callback (negative class). |
| `BENIGN_WITHOUT_CALLBACK` | `0` | Screening-assessed benign finding not requiring recall (negative class). |

- **Combined Binary Counts (Case/Abnormality Level, n=3,568):** `0 (Benign)` = `2,111`, `1 (Malignant)` = `1,457`

## 3. Dataset-by-Pathology Breakdown

| Dataset | Split | Type | Pathology | Binary | Cases |
|---|---|---|---|---:|---:|
| `calc_test` | `test` | `calcification` | `BENIGN` | 0 | 130 |
| `calc_test` | `test` | `calcification` | `BENIGN_WITHOUT_CALLBACK` | 0 | 67 |
| `calc_test` | `test` | `calcification` | `MALIGNANT` | 1 | 129 |
| `calc_train` | `train` | `calcification` | `BENIGN` | 0 | 528 |
| `calc_train` | `train` | `calcification` | `BENIGN_WITHOUT_CALLBACK` | 0 | 474 |
| `calc_train` | `train` | `calcification` | `MALIGNANT` | 1 | 544 |
| `mass_test` | `test` | `mass` | `BENIGN` | 0 | 194 |
| `mass_test` | `test` | `mass` | `BENIGN_WITHOUT_CALLBACK` | 0 | 37 |
| `mass_test` | `test` | `mass` | `MALIGNANT` | 1 | 147 |
| `mass_train` | `train` | `mass` | `BENIGN` | 0 | 577 |
| `mass_train` | `train` | `mass` | `BENIGN_WITHOUT_CALLBACK` | 0 | 104 |
| `mass_train` | `train` | `mass` | `MALIGNANT` | 1 | 637 |

## 4. Multi-Abnormality & Conflicting Label Audit (Image vs Patient Level)

- **Unique `img_series_uid` with >1 Abnormality Row:** `293` (out of `3,103`)
- **Unique `img_series_uid` with Mixed Raw Pathology:** `19`
- **Unique `img_series_uid` with Mixed Binary Label (0 and 1 on same image):** `17`
- **Physical SHA-256 Full Mammograms with Mixed Raw Pathology:** `39`
- **Physical SHA-256 Full Mammograms with Mixed Binary Label (0 and 1 on same physical mammogram!):** `33`
- **Patients (`patient_id`) with Multiple Cases:** `1,230` (out of `1,566`)
- **Patients with Mixed Raw Pathology:** `66`
- **Patients with Mixed Binary Label (`0` and `1` across abnormalities/breasts):** `56`

### Critical Research Handling Rule for Image-Level vs Abnormality-Level Classification

- CBIS-DDSM CSVs are **abnormality-level** (`abnormality id`), not full-image-level: multiple abnormalities can point to the exact same full mammogram (`img_series_uid` or identical physical `sha256`).
- When an image contains both a malignant abnormality (`1`) and a benign abnormality (`0`), **full-image classification cannot treat the two rows as independent samples across splits or duplicate conflicting labels silently**.
- Therefore, the manifest preserves every abnormality row with its exact `pathology` and `binary_label`, and also records `image_max_binary_label` / `has_mixed_binary_labels_on_image` so downstream full-mammogram models (E1–E4) can aggregate cleanly at image level (`max(binary_label)`) and never leak multi-abnormality images across splits.

### Physical Mammograms with Both Benign (`0`) and Malignant (`1`) Findings

- Patients=`P_00652`, Datasets=`calc_train,mass_test`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00600`, Datasets=`calc_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01725`, Datasets=`calc_train,mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01635`, Datasets=`calc_test,mass_train`, Cases=2, Raw=`BENIGN_WITHOUT_CALLBACK,MALIGNANT`
- Patients=`P_00969`, Datasets=`calc_train,mass_test`, Cases=3, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00601`, Datasets=`calc_train,mass_test`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01840`, Datasets=`calc_train,mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01819`, Datasets=`calc_train`, Cases=2, Raw=`BENIGN_WITHOUT_CALLBACK,MALIGNANT`
- Patients=`P_01365`, Datasets=`calc_train,mass_test`, Cases=2, Raw=`BENIGN_WITHOUT_CALLBACK,MALIGNANT`
- Patients=`P_00797`, Datasets=`mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00600`, Datasets=`calc_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00419`, Datasets=`mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00710`, Datasets=`calc_train,mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01635`, Datasets=`calc_test,mass_train`, Cases=2, Raw=`BENIGN_WITHOUT_CALLBACK,MALIGNANT`
- Patients=`P_01819`, Datasets=`calc_train`, Cases=2, Raw=`BENIGN_WITHOUT_CALLBACK,MALIGNANT`
- Patients=`P_01297`, Datasets=`calc_train,mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00937`, Datasets=`calc_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00797`, Datasets=`mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01502`, Datasets=`calc_test,mass_test`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00419`, Datasets=`mass_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01284`, Datasets=`calc_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01103`, Datasets=`mass_train`, Cases=3, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00937`, Datasets=`calc_train`, Cases=2, Raw=`BENIGN,MALIGNANT`
- Patients=`P_01103`, Datasets=`mass_train`, Cases=3, Raw=`BENIGN,MALIGNANT`
- Patients=`P_00969`, Datasets=`calc_train,mass_test`, Cases=5, Raw=`BENIGN,MALIGNANT`
- ... and 8 more (see CSV).

- Summary CSV: `data/processed/reports/label_validation_summary.csv`
- Physical image conflict CSV: `data/processed/reports/image_level_label_conflicts.csv`
- Patient conflict CSV: `data/processed/reports/patient_level_label_conflicts.csv`
