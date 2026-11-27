# Phase 2A — Path Normalization & Exact DICOM Mapping Diagnosis

## 1. Root Cause of `verify_exact_dicom_mapping.py` Returning Zero Matches

The zero-match result did **not** indicate missing files. It was caused by a structural path schema mismatch between the original TCIA CBIS-DDSM CSVs and Kaggle's repackaged `dicom_info.csv`:

| Field | Actual Format | Example from `mass_case_description_train_set.csv` / `dicom_info.csv` |
|---|---|---|
| Case CSV `image file path` | `<CaseFolder>/<StudyInstanceUID>/<SeriesInstanceUID>/000000.dcm` | `Mass-Training_P_00001_LEFT_CC/1.3.6.1.4.1.9590.100.1.2.422112722213189649807611434612228974994/1.3.6.1.4.1.9590.100.1.2.342386194811267636608694132590482924515/000000.dcm` |
| `dicom_info.csv` `file_path` | `CBIS-DDSM/dicom/<SeriesInstanceUID>/<1-xxx\|2-xxx>.dcm` | `CBIS-DDSM/dicom/1.3.6.1.4.1.9590.100.1.2.342386194811267636608694132590482924515/1-211.dcm` |
| `dicom_info.csv` `image_path` | `CBIS-DDSM/jpeg/<SeriesInstanceUID>/<1-xxx\|2-xxx>.jpg` | `CBIS-DDSM/jpeg/1.3.6.1.4.1.9590.100.1.2.342386194811267636608694132590482924515/1-211.jpg` |

### Specific Root Causes Identified

1. **Dropped Path Hierarchy & Renamed Filenames:** During Kaggle DICOM-to-JPEG packaging, `<CaseFolder>/<StudyInstanceUID>/` was stripped and original filenames (`000000.dcm`, `000001.dcm`) were renumbered (`1-172.dcm`, `2-204.dcm`). Therefore, comparing the full CSV string against `file_path.split('CBIS-DDSM/dicom/')[-1]` can **never** match (`0 / 3,568`).
2. **Embedded Trailing Newlines (`\n`) in CSV Strings:** All `1,696` mass `ROI mask file path` strings and all `1,872` calc `cropped image file path` strings contain an embedded trailing `\n` inside CSV quotes.
3. **Shared `SeriesInstanceUID` Folders for Cropped & ROI Mask Pairs:** In `3,463` folders, `cropped images` and `ROI mask images` share the exact same `SeriesInstanceUID` directory (e.g., `CBIS-DDSM/dicom/1.3.6.1.4.1.9590.100.1.2.296736403313792599626368780122205399650/1-250.dcm, CBIS-DDSM/dicom/1.3.6.1.4.1.9590.100.1.2.296736403313792599626368780122205399650/2-249.dcm`). Thus folder UID alone is insufficient when disambiguating cropped vs ROI masks, whereas `SeriesInstanceUID` + `StudyInstanceUID` + `BitsAllocated` + `SeriesDescription` + `meta.csv` + filename order uniquely identifies every record.

## 2. Filesystem Synchronization Check

- `dicom_info.csv` total rows: `10,237` (unique `file_path`: `10,237`, unique `image_path`: `10,237`)
- Local JPEG files on disk: `10,237` across `6,774` folders
- Files in `dicom_info.csv` missing on disk: `0`
- Extra files on disk absent from `dicom_info.csv`: `0`
- `meta.csv` SeriesInstanceUIDs missing from `dicom_info.csv` and disk: `['1.3.6.1.4.1.9590.100.1.2.348822970413183698610798947061334416506']`

## 3. Dataset-by-Role Path Matching Summary

| Dataset | Role | Records | Legacy Exact Key | `SeriesUID` in `dicom_info` | `SeriesUID` in `meta.csv` | `SeriesUID` on Disk | Embedded `\n` |
|---|---|---:|---:|---:|---:|---:|---:|
| `mass_train` | `full_mammogram` | 1,318 | 0 | 1,318 | 1,318 | 1,318 | 0 |
| `mass_train` | `cropped_image` | 1,318 | 0 | 1,318 | 1,318 | 1,318 | 0 |
| `mass_train` | `roi_mask` | 1,318 | 0 | 1,318 | 1,318 | 1,318 | 1,318 |
| `mass_test` | `full_mammogram` | 378 | 0 | 378 | 378 | 378 | 0 |
| `mass_test` | `cropped_image` | 378 | 0 | 378 | 378 | 378 | 0 |
| `mass_test` | `roi_mask` | 378 | 0 | 378 | 378 | 378 | 378 |
| `calc_train` | `full_mammogram` | 1,546 | 0 | 1,546 | 1,546 | 1,546 | 0 |
| `calc_train` | `cropped_image` | 1,546 | 0 | 1,545 | 1,546 | 1,545 | 1,546 |
| `calc_train` | `roi_mask` | 1,546 | 0 | 1,545 | 1,546 | 1,545 | 0 |
| `calc_test` | `full_mammogram` | 326 | 0 | 326 | 326 | 326 | 0 |
| `calc_test` | `cropped_image` | 326 | 0 | 326 | 326 | 326 | 326 |
| `calc_test` | `roi_mask` | 326 | 0 | 326 | 326 | 326 | 0 |

- CSV output saved to: `data/processed/reports/path_normalization_audit.csv`
