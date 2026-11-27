# Phase 5 — Patient-Level & Participant-Level Leakage Audit Report

## 1. Supplied Split Patient Overlap Summary

- **Total Unique `patient_id`s (Combined):** `1,566`
- **Training `patient_id`s (`mass_train` ∪ `calc_train`):** `1,248`
- **Testing `patient_id`s (`mass_test` ∪ `calc_test`):** `349`
- **Overlapping `patient_id`s Between Train & Test:** `31`

### Pairwise `patient_id` Counts Across the Four CSVs

- `mass_train`: `691` | `mass_test`: `201` | overlap(`mass_train`, `mass_test`): `0`
- `calc_train`: `602` | `calc_test`: `151` | overlap(`calc_train`, `calc_test`): `0`
- overlap(`mass_train`, `calc_train`): `45`
- overlap(`mass_train`, `calc_test`): `13`
- overlap(`calc_train`, `mass_test`): `18`

## 2. Participant Independence Investigation (Can Multiple `P_xxxxx` IDs Be One Person?)

We tested **five independent linking signals** across all 3,568 cases and 10,237 DICOM metadata records:

1. **Shared `StudyInstanceUID` across distinct `patient_id`s:** `0`
2. **Shared `SeriesInstanceUID` across distinct `patient_id`s:** `0`
3. **Identical File SHA-256 across distinct `patient_id`s:** `0`
4. **Coarse 8x8 Perceptual dHash exact collisions across distinct `patient_id`s (full mammograms):** `30` groups — **all verified false positives** via 128x128 pixel comparison (minimum MAE = `6.55` on 0–255 scale; distinct breast sides/dimensions; coarse `8x8` horizontal gradient captures standard mammogram silhouette).
5. **Cross-patient exact-dimension pairs with 64x64 pixel MAE < 5.0:** Verified separately (`0` pairs found).
6. **`PatientName` vs `PatientID` mismatch count in `dicom_info.csv`:** `0`

### Explicitly Documented CBIS-DDSM Metadata Limitation

- In TCIA/Kaggle CBIS-DDSM metadata, `PatientBirthDate`, `PatientSex`, `AccessionNumber`, and `ReferringPhysicianName` are `100%` stripped (all null) for HIPAA de-identification, and `PatientName` only mirrors `P_xxxxx`.
- Original DDSM source film identifiers (e.g., `B_3001_1`) are **not** preserved in `dicom_info.csv` or the 4 case CSVs.
- Therefore, while **0 cross-`P_xxxxx` overlaps** exist in `StudyInstanceUID`, `SeriesInstanceUID`, `SHA-256`, or verified pixel similarity (`MAE < 5.0`), **it is impossible to rule out with 100% certainty from the supplied CSVs alone whether two distinct `P_xxxxx` IDs could correspond to different screening exams of the same physical person** (CBIS-DDSM documentation notes each DDSM case received a randomized `P_` identifier per curated submission). Consequently, `patient_id` (`P_xxxxx`) merged with any cross-linked UID/hash components is the **finest verifiable participant identifier (`participant_id`)**, and this limitation must be stated in the research paper.

## 3. Exact Overlapping Patients Across Supplied Train & Test Splits (`31` Patients)

| `patient_id` | Datasets | Cases | Unique Full Images | Unique Views | Pathologies |
|---|---|---:|---:|---|---|
| `P_00016` | `calc_train,mass_test` | 4 | 2 (UIDs: 4) | CC,MLO | `MALIGNANT` |
| `P_00041` | `calc_test,mass_train` | 4 | 2 (UIDs: 4) | CC,MLO | `BENIGN_WITHOUT_CALLBACK` |
| `P_00159` | `calc_train,mass_test` | 3 | 3 (UIDs: 3) | CC,MLO | `BENIGN_WITHOUT_CALLBACK` |
| `P_00394` | `calc_train,mass_test` | 3 | 2 (UIDs: 2) | MLO | `BENIGN_WITHOUT_CALLBACK` |
| `P_00495` | `calc_test,mass_train` | 6 | 2 (UIDs: 4) | CC,MLO | `BENIGN,BENIGN_WITHOUT_CALLBACK` |
| `P_00510` | `calc_train,mass_test` | 14 | 4 (UIDs: 6) | CC,MLO | `BENIGN_WITHOUT_CALLBACK` |
| `P_00591` | `calc_train,mass_test` | 5 | 2 (UIDs: 3) | CC,MLO | `MALIGNANT` |
| `P_00601` | `calc_train,mass_test` | 4 | 2 (UIDs: 4) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_00639` | `calc_train,mass_test` | 3 | 3 (UIDs: 3) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_00652` | `calc_train,mass_test` | 3 | 2 (UIDs: 3) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_00678` | `calc_test,mass_train` | 3 | 2 (UIDs: 3) | CC,MLO | `MALIGNANT` |
| `P_00723` | `calc_test,mass_train` | 4 | 1 (UIDs: 2) | MLO | `BENIGN` |
| `P_00753` | `calc_test,mass_train` | 4 | 4 (UIDs: 4) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_00882` | `calc_train,mass_test` | 4 | 4 (UIDs: 4) | CC,MLO | `BENIGN` |
| `P_00906` | `calc_test,mass_train` | 5 | 2 (UIDs: 4) | CC,MLO | `MALIGNANT` |
| `P_00924` | `calc_train,mass_test` | 9 | 4 (UIDs: 5) | CC,MLO | `BENIGN_WITHOUT_CALLBACK` |
| `P_00969` | `calc_train,mass_test` | 8 | 2 (UIDs: 4) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_01108` | `calc_train,mass_test` | 4 | 4 (UIDs: 4) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_01152` | `calc_test,mass_train` | 6 | 2 (UIDs: 4) | CC,MLO | `BENIGN` |
| `P_01179` | `calc_test,mass_train` | 3 | 2 (UIDs: 3) | CC,MLO | `MALIGNANT` |
| `P_01237` | `calc_test,mass_train` | 3 | 3 (UIDs: 3) | CC,MLO | `BENIGN` |
| `P_01307` | `calc_train,mass_test` | 4 | 4 (UIDs: 4) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_01365` | `calc_train,mass_test` | 3 | 2 (UIDs: 3) | CC,MLO | `BENIGN_WITHOUT_CALLBACK,MALIGNANT` |
| `P_01467` | `calc_train,mass_test` | 3 | 2 (UIDs: 3) | CC,MLO | `MALIGNANT` |
| `P_01566` | `calc_train,mass_test` | 7 | 4 (UIDs: 4) | CC,MLO | `BENIGN` |
| `P_01605` | `calc_train,mass_test` | 3 | 2 (UIDs: 3) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_01621` | `calc_test,mass_train` | 4 | 4 (UIDs: 4) | CC,MLO | `BENIGN` |
| `P_01635` | `calc_test,mass_train` | 6 | 4 (UIDs: 6) | CC,MLO | `BENIGN_WITHOUT_CALLBACK,MALIGNANT` |
| `P_01741` | `calc_train,mass_test` | 4 | 4 (UIDs: 4) | CC,MLO | `BENIGN,MALIGNANT` |
| `P_01803` | `calc_test,mass_train` | 4 | 2 (UIDs: 4) | CC,MLO | `MALIGNANT` |
| `P_01883` | `calc_test,mass_train` | 3 | 3 (UIDs: 3) | CC,MLO | `BENIGN,MALIGNANT` |

## 4. Multi-Abnormality & Multi-View Statistics

- Patients with >1 abnormality record: `1,230 / 1,566`
- Patients with >1 unique full mammogram (`SeriesInstanceUID`): `1,227`
- Patients with >1 view (`CC` and `MLO`): `1,219`

## 5. Conclusion for Model Training & Splitting

- **DO NOT use the supplied train/test CSV division as-is.** All `31` overlapping patients (and exact byte-identical full mammograms crossing splits!) leak patient/image information between `train` and `test`.
- New splits MUST group by `participant_id` (`patient_id`), ensuring `0` participant overlap and `0` duplicate image hash overlap across `train`, `val`, and `test`.

- Patient overlap table: `data/processed/reports/leakage_patient_overlaps.csv`
- Participant cluster mapping: `data/processed/reports/leakage_participant_clusters.csv`
