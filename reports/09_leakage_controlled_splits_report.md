# Phase 7 — Leakage-Controlled Train / Validation / Test Splits Report

- **Grouping Unit:** `participant_id` (derived from `patient_id` + connected UID/SHA-256 verification)
- **Target Proportions:** `70%` Train / `15%` Validation / `15%` Independent Test
- **Fixed Random Seed:** `42`
- **Cross-Split Overlap Checks:**
  - `participant_id` overlap (`train ∩ val`, `train ∩ test`, `val ∩ test`): `0`, `0`, `0`
  - `patient_id` overlap (`train ∩ val`, `train ∩ test`, `val ∩ test`): `0`, `0`, `0`
  - `jpeg_sha256` duplicate image overlap (`train ∩ val`, `train ∩ test`, `val ∩ test`): `0`, `0`, `0`

## 1. Case-Level Split Distribution (`n=3,568`)

| Split | Participants | Cases | Benign (`0`) | Malignant (`1`) | Malignant % | Mass Cases | Calc Cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 1,096 (70.0%) | 2,537 (71.1%) | 1,514 | 1,023 | 40.32% | 1,192 | 1,345 |
| `val` | 235 (15.0%) | 526 (14.7%) | 315 | 211 | 40.11% | 253 | 273 |
| `test` | 235 (15.0%) | 505 (14.2%) | 282 | 223 | 44.16% | 251 | 254 |

## 2. Unique Physical Full-Mammogram Split Distribution (`n=3,032`)

This deduplicated image-level view guarantees one row per unique JPEG file (`jpeg_sha256`) for full-image E1–E4 classification and generative model training without duplicate image inflation:

| Split | Participants | Unique Images | Benign (`0`) | Malignant (`1`) | Malignant % | Mixed-Label Images |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 1,096 | 2,137 (70.5%) | 1,192 | 945 | 44.22% | 24 |
| `val` | 235 | 454 (15.0%) | 255 | 199 | 43.83% | 5 |
| `test` | 235 | 441 (14.5%) | 238 | 203 | 46.03% | 4 |

## 3. Experimental Protocol Rules for E1–E4

- **Independent Fixed Test Set:** `data/processed/splits/test_unique_images.csv` (and `test_cases.csv`) MUST remain completely untouched and identical across E1, E2, E3, and E4.
- **Validation Set:** `data/processed/splits/val_unique_images.csv` contains real images only (never synthetic images) for model selection and early stopping.
- **Generative Training Isolation:** GAN (E3) and Diffusion (E4) models MUST be trained strictly on `train_unique_images.csv` (or `train_cases.csv`) without access to `val` or `test`.

## 4. Split Files Generated

- `data/processed/splits/cbis_ddsm_splits_cases.csv`
- `data/processed/splits/train_cases.csv`, `val_cases.csv`, `test_cases.csv`
- `data/processed/splits/cbis_ddsm_splits_unique_images.csv`
- `data/processed/splits/train_unique_images.csv`, `val_unique_images.csv`, `test_unique_images.csv`
