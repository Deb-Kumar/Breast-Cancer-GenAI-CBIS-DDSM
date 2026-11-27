# 11 — Independent Research-Readiness Review (CBIS-DDSM Dataset Preparation)

- **Review Date:** 2026-11-27
- **Project:** *Evaluating the Downstream Utility of Generative AI-Based Synthetic Mammography Data for Breast Cancer Classification* (Experiments E1–E4)
- **Scope:** Independent audit of `data/processed/manifests/`, `data/processed/splits/`, `data/processed/reports/`, `reports/`, and `src/` without modifying any existing data, scripts, or split artifacts.

---

## Executive Verdict

**VERDICT: `READY FOR MODEL DEVELOPMENT` (for full-field mammogram E1–E4 experiments using `*_unique_images.csv`)**

> **Conditional Scope Note:** Full-field mammogram classification and generative modeling (E1–E4) are **ready to proceed** on `data/processed/splits/train_unique_images.csv`, `val_unique_images.csv`, and `test_unique_images.csv`. However, **ROI/cropped-patch modeling (`*_cases.csv`) requires resolving 2 documented crop/ROI records first**, and a **downstream image preprocessing & PyTorch/generative environment setup step** is still required before model training begins.

---

## 1. Verification of the 33 Mixed-Label Physical Images & Associated Abnormalities

Independent inspection of [cbis_ddsm_unique_image_manifest.csv](file:///d:/Breast-Cancer-GenAI/data/processed/manifests/cbis_ddsm_unique_image_manifest.csv) and [cbis_ddsm_manifest.csv](file:///d:/Breast-Cancer-GenAI/data/processed/manifests/cbis_ddsm_manifest.csv) confirms:

- **Exact Count:** `33` unique physical full mammogram images (`jpeg_sha256`, `1.09%` of `3,032` unique images) map to **`72` abnormality records** (`2.02%` of `3,568` cases) containing both `binary_label = 0` (`BENIGN` or `BENIGN_WITHOUT_CALLBACK`) and `binary_label = 1` (`MALIGNANT`).
- **Structural Origin of the 33 Mixed-Label Images:**
  - **`15` single-`SeriesInstanceUID` images:** Multi-abnormality exams within a single dataset submission (`9` calcification-only, `6` mass-only) where two or more distinct lesions on the same mammogram have opposite binary pathology.
  - **`18` cross-`SeriesInstanceUID` duplicate `SHA-256` pairs:** Identical physical mammograms exported into both `mass` and `calcification` CSVs (`16` where each submission individually had homogeneous labels — e.g., benign mass + malignant calcification on the exact same film — plus `2` where one submission also had mixed intra-UID abnormalities, e.g., `P_00969`).
  - **Official-split leakage in raw CBIS-DDSM:** `9` of these `33` mixed-label images crossed the original `train`/`test` boundary (e.g., `P_00652`, `P_00969`, `P_01365`, `P_01605`, `P_01635` — benign in one split and malignant on the identical image in the opposite split).
- **Placement in Leakage-Controlled Splits:**
  - `train`: `24` images | `val`: `5` images | `test`: `4` images | **Cross-split overlap: `0`**.

---

## 2. Scientific Appropriateness of `image_binary_label = max(binary_label)`

- **Assessment: Scientifically and clinically appropriate for full-field mammogram binary classification.**
- **Clinical Justification:** In full-mammogram screening/diagnostic classification ("does this mammogram contain malignancy?"), an image depicting both a benign lesion and a biopsy-confirmed malignant lesion **genuinely contains malignant disease (`1`)**. Labeling such an image `0` would inject false-negative ground truth into training and test evaluation. This matches standard radiological exam-level worst-finding ground truth.
- **Important Methodological Distinctions for E1–E4:**
  1. **Full-image models (E1–E4):** Use `image_binary_label = max(binary_label)` from `*_unique_images.csv`. Note that `24 / 945` (`2.54%`) malignant training images also harbor a co-occurring benign lesion; similarly, `4 / 203` (`1.97%`) malignant test images are mixed-label. Because `has_mixed_binary_labels` is explicitly flagged, researchers can run an effortless secondary sensitivity evaluation excluding the `33` mixed-label images (`n = 437` test images vs `n = 441`).
  2. **Cropped-ROI / patch models (if ever added later):** Must **never** use `image_binary_label`; they must use abnormality-level `binary_label` (`*_cases.csv`), because a cropped benign lesion patch does not depict the separate malignant finding.

---

## 3. Participant-Level Train / Validation / Test Split Verification & Reproducibility

Independent recomputation and cross-tabulation confirm:

- **Strict Grouping & Zero Leakage:** `1,566` unique `participant_id`s split into `1,096` train (`70.0%`), `235` val (`15.0%`), and `235` test (`15.0%`), with **`0` overlaps** across `participant_id`, `patient_id`, and `jpeg_sha256`.
- **Reproducibility:** Deterministic given `RANDOM_SEED = 42` and sorted `participant_id` ordering (`CHK_10: exact_match=True`). Downstream experiments must consume the persisted CSVs in `data/processed/splits/` directly to remain invariant across future library upgrades.
- **Covariate & Class Balance Across Splits (`*_unique_images.csv`):**

| Metric | `train` (`n=2,137`) | `val` (`n=454`) | `test` (`n=441`) |
|---|---:|---:|---:|
| Participants | `1,096` (`70.0%`) | `235` (`15.0%`) | `235` (`15.0%`) |
| Malignant Rate (`image_binary_label=1`) | `44.22%` | `43.83%` | `46.03%` |
| Modality (`calc` / `mass` / `both`) | `1,025` / `1,063` / `49` | `214` / `231` / `9` | `201` / `227` / `13` |
| View (`CC` / `MLO`) | `1,007` / `1,130` | `213` / `241` | `208` / `233` |
| Laterality (`LEFT` / `RIGHT`) | `1,104` / `1,033` | `231` / `223` | `224` / `217` |
| Mean Width × Height (px) | `3103.0 × 5244.6` | `3119.7 × 5251.1` | `3086.2 × 5251.6` |

- **Observation on Minor Class-Rate Drift (`44.22%` train vs `46.03%` test; `40.32%` vs `44.16%` case-level):** Caused solely by natural lesion/image multiplicity variance across the `235` test participants when stratifying strictly at the participant level. This `+1.81` percentage-point image-level difference is well within sampling variance and must not be adjusted by splitting a participant across sets.

---

## 4. Duplicate Physical Image Consistency Across Experiments

- **Full Mammograms (`71` exact `SHA-256` pairs = `142` files, `183` case rows):**
  - Across all `71` duplicate pairs, there are **`0` disagreements** on `laterality`, `image_view`, `breast_density`, `image_width`, `image_height`, `patient_id`, or `participant_id`.
  - In `cbis_ddsm_unique_image_manifest.csv` and `*_unique_images.csv`, all `71` duplicate pairs are collapsed to `1` row per `jpeg_sha256` (`3,032` unique images total), preventing duplicate-image overweighting in E1–E4 classifiers and GAN/diffusion training.
- **Cropped Images & ROI Masks:** Verified **`0` exact `SHA-256` duplicates** among cropped images or ROI masks.
- **Critical Usage Guardrail:** `train_cases.csv`, `val_cases.csv`, and `test_cases.csv` intentionally retain all `3,568` abnormality rows (meaning multi-abnormality `SeriesInstanceUID`s and the `71` duplicate `SHA-256` pairs appear multiple times inside the same split). **All full-mammogram experiments (E1–E4) MUST load `*_unique_images.csv`, never `*_cases.csv`.**

---

## 5. Manifest Completeness for Training & GAN/Diffusion Experiments (E1–E4)

- **`cbis_ddsm_unique_image_manifest.csv` (`3,032` rows, `0` missing values):** Contains `image_id`, `jpeg_sha256`, `patient_id`, `participant_id`, `jpeg_path`, `dicom_folder_uids`, `case_ids`, `dataset_types`, `original_splits`, `laterality`, `image_view`, `breast_density`, `image_width`, `image_height`, `abnormality_count`, `pathologies`, `image_binary_label`, `has_mixed_binary_labels`, `verified_image_type`, `verification_status`. Sufficient for unconditional and class/view/laterality/density-conditioned GAN & Diffusion training (E3/E4) and real/augmented classification (E1/E2).
- **`cbis_ddsm_manifest.csv` (`3,568` rows):** Preserves abnormality-level provenance, `assessment`, `subtlety`, `cropped_jpeg_path`, `roi_jpeg_path`, and verification flags; only `cropped_jpeg_path` and `roi_jpeg_path` have `2` missing values (documented below).
- **Information Not Currently Embedded in Manifests (Required Only for Specialized Extensions):**
  1. Lesion morphology sub-columns (`mass shape`, `mass margins`, `calc type`, `calc distribution`) are not duplicated into `cbis_ddsm_manifest.csv` (recoverable from raw CSVs via `source_csv` + row index in `case_id`).
  2. Normalized/resized image tensors or bounding boxes are not yet materialized (expected, as preprocessing follows audit completion).

---

## 6. Remaining Data Leakage Risks, Label Risks, and Methodological Problems

1. **Unverifiable HIPAA De-identification Boundary (`participant_id`):** `PatientBirthDate`, `PatientSex`, `AccessionNumber`, and `ReferringPhysicianName` are `100%` null in `dicom_info.csv`, `PatientName` mirrors `P_xxxxx`, and original DDSM film IDs were stripped. Although `0` cross-`P_xxxxx` overlaps exist in `StudyInstanceUID`, `SeriesInstanceUID`, `SHA-256`, or `64×64` pixel similarity (`MAE < 5.0`), two distinct `P_xxxxx` IDs could theoretically originate from separate visits of one person. This is a dataset-intrinsic CBIS-DDSM limitation and must be cited in the thesis methodology.
2. **Modality-to-Label Base Rate Difference (`calc` vs `mass`):** In unique images, `calcification`-only images are `40.69%` malignant, `mass`-only images are `47.14%` malignant, and `calcification,mass` overlapping images (`71`) are `61.97%` malignant. Because `dataset_types` is well balanced across `train`/`val`/`test`, split leakage is absent, but E3/E4 generators must balance or condition carefully so synthetic samples do not distort mass/calc proportions.
3. **246 Missing-`SeriesDescription` Full Mammograms (`calc_test`):** Distributed across `train` (`218` case rows), `val` (`26`), and `test` (`38`) in the new splits; JPEG pixels carry no DICOM `SeriesDescription` metadata, and all `246` passed `16-bit`, `1`-file folder, `meta.csv`, and pixel-histogram verification. No shortcut leakage exists.
4. **Input Resolution, Margins & Film Markers:** Full mammograms span `1531–5431 × 3256–7111` px with scanned film borders, white margins, and radiopaque view markers (`LCC`, `RMLO`). Before E1–E4 training, deterministic foreground cropping/padding and uniform intensity/aspect normalization must be applied identically across `train`, `val`, and `test` (fitting any dataset-level normalization statistics strictly on `train` only!).
5. **Encoded `0` Values in Clinical Metadata:** `breast_density == 0` occurs in `2` rows (`P_01743`, placed in `train`), `assessment == 0` in `238` rows (BI-RADS 0 incomplete), and `subtlety == 0` in `2` rows (`P_00710`). Do not treat `0` as ordinal severity in conditional GAN/diffusion embeddings.
6. **Cropped/ROI Exceptions (Affecting ROI-level work only):**
   - `calc_train__0344__P_00474_LEFT_MLO_abn1`: `cropped_jpeg_path` and `roi_jpeg_path` are `NaN` (`AMBIGUOUS_SINGLE_CROPPED` / `AMBIGUOUS_SINGLE_ROI`) because the raw CSV columns were transposed, even though `1-207.jpg` (cropped) and `1-224.jpg` (ROI) exist on disk.
   - `calc_train__1216__P_01563_RIGHT_MLO_abn2`: cropped and ROI mask files are permanently absent from `dicom_info.csv` and `data/raw/jpeg/` (`MISSING_SERIES_UID`).
7. **Legacy Root Files & Scripts:** `src/*.py`, `data/raw/csv/inspect_dataset.py`, and root-level intermediate CSVs (`calc_test_exact_mapping.csv`, `full_image_candidate_pairs.csv`, etc.) remain on disk for historical audit provenance; downstream modeling scripts must ignore them completely.
8. **Deep Learning Package Gap:** `requirements.txt` currently covers only audit and data preparation (`pandas`, `numpy`, `pillow`, `scikit-learn`, `scipy`, `matplotlib`, `pytest`); `torch`, `torchvision`, `diffusers`/GAN dependencies must be installed in the modeling phase.

---

## Unresolved Issues Summary

| ID | Issue | Impact on Full-Image E1–E4 | Impact on ROI-Level Work | Resolution / Action |
|---|---|---|---|---|
| `ISS-01` | HIPAA removal of original DDSM film IDs & `PatientBirthDate` | Low / theoretical cross-`P_` exam risk (`0` UID/hash/pixel links found) | Low | Document limitation in thesis; group by `participant_id` |
| `ISS-02` | `calc_train__1216__P_01563_RIGHT_MLO_abn2` missing cropped/ROI JPEGs | None (full mammogram verified) | High (patch missing) | Exclude only from ROI-patch pipelines |
| `ISS-03` | `calc_train__0344__P_00474_LEFT_MLO_abn1` raw CSV cropped/ROI columns swapped | None (full mammogram verified) | Medium (`NaN` in manifest) | Swap/resolve UIDs if ROI training is added later |
| `ISS-04` | `mass_test__0191__P_00924_RIGHT_CC_abn1` DICOM `PatientOrientation=MLO` typo | None (manifest `image_view=CC` verified via film marker) | None | Keep `image_view=CC` |
| `ISS-05` | `33` mixed-label physical images (`24` train / `5` val / `4` test) | Handled via `max(binary_label)` | None | Run optional clean-set sensitivity eval (`has_mixed_binary_labels == False`) |
| `ISS-06` | `breast_density=0` (`P_01743`), `subtlety=0` (`P_00710`), `assessment=0` (`238` rows) | Only affects conditional models using those fields | Same | Treat `0` as unknown/missing category, not numeric `0` |
| `ISS-07` | High-res heterogeneous images (`1531–5431 × 3256–7111`) + film borders/markers | Requires preprocessing before training | Requires preprocessing | Build reproducible preprocessing pipeline fitted strictly on `train` |

---

## Final Recommendation

**`READY FOR MODEL DEVELOPMENT`** — Proceed to preprocessing design and Experiments **E1–E4** using **`data/processed/splits/train_unique_images.csv`**, **`val_unique_images.csv`**, and **`test_unique_images.csv`**, keeping `test_unique_images.csv` locked and untouched across all experiments, fitting all image normalization/augmentation/generative models strictly on `train_unique_images.csv`, and honoring the guardrails listed in Section 6.
