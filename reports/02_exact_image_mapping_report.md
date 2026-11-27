# Phase 2B — Exact CSV-to-DICOM-to-JPEG Mapping Report

- **Total Case Records Audited:** `3,568`
- **Unique Full Mammogram `SeriesInstanceUID`s:** `3,103`
- **Full Mammograms Verified on Disk:** `3,568 / 3,568`
- **Unresolved Full Mammograms:** `0`

## 1. Full Mammogram Mapping Status Breakdown

| Dataset | Mapping Status | Verification Status | Cases |
|---|---|---|---:|
| `calc_test` | `VERIFIED_EXPLICIT` | `VERIFIED` | 44 |
| `calc_test` | `VERIFIED_MULTI_EVIDENCE` | `CONFIRMED_META_AND_UID_PENDING_PIXEL_CHECK` | 282 |
| `calc_train` | `VERIFIED_EXPLICIT` | `VERIFIED` | 1,546 |
| `mass_test` | `VERIFIED_EXPLICIT` | `VERIFIED` | 377 |
| `mass_test` | `VERIFIED_EXPLICIT` | `VERIFIED_VIEW_MISMATCH_FLAG` | 1 |
| `mass_train` | `VERIFIED_EXPLICIT` | `VERIFIED` | 1,318 |

## 2. Cropped Image & ROI Mask Mapping Anomalies

- **Anomalous Cropped/ROI Records:** `2` case(s)
  - `calc_train__0344__P_00474_LEFT_MLO_abn1`: cropped=`AMBIGUOUS_SINGLE_CROPPED` (`1.3.6.1.4.1.9590.100.1.2.27611247910023474515584644283556391565`), roi=`AMBIGUOUS_SINGLE_ROI` (`1.3.6.1.4.1.9590.100.1.2.323173986211744534717152497940376023803`) — `cropped image file path` and `ROI mask file path` columns are transposed in the raw CSV (both files exist on disk with swapped `SeriesInstanceUID`s); full mammogram IS present and verified.
  - `calc_train__1216__P_01563_RIGHT_MLO_abn2`: cropped=`MISSING_SERIES_UID` (`1.3.6.1.4.1.9590.100.1.2.348822970413183698610798947061334416506`), roi=`MISSING_SERIES_UID` (`1.3.6.1.4.1.9590.100.1.2.348822970413183698610798947061334416506`) — series absent from `dicom_info.csv` and `data/raw/jpeg/` (present in `meta.csv` with `ImageCount=2`); full mammogram IS present and verified.

## 3. Metadata Cross-Check Anomalies (View / Laterality / StudyUID / PatientID)

- `StudyInstanceUID` matches: `3,568 / 3,568`
- `patient_id` matches: `3,568 / 3,568`
- `Laterality` matches: `3,568 / 3,568`
- `image view` vs `PatientOrientation` mismatches: `1`
  - `mass_test__0191__P_00924_RIGHT_CC_abn1` (`Mass-Test_P_00924_RIGHT_CC`): CSV `image view` = `CC`, DICOM `PatientOrientation` = `MLO`, `jpeg_path` = `data/raw/jpeg/1.3.6.1.4.1.9590.100.1.2.80498641111280800807291969642715338491/1-295.jpg` (3104x4600). Requires visual/pixel check in Phase 3.

- Detailed mapping table: `data/processed/reports/case_image_mapping.csv`
