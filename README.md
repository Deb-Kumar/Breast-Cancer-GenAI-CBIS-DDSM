# Mammography GenAI Benchmark (`CBIS-DDSM`)

> **Evaluating the Downstream Utility of Generative AI-Based Synthetic Mammography Data for Breast Cancer Classification**

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14%2Bcu126-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CBIS--DDSM-0A66C2)](https://www.cancerimagingarchive.net/collection/cbis-ddsm/)
[![Tests](https://img.shields.io/badge/Tests-10%2F10%20Passing-2EA44F)](tests/)
[![Status](https://img.shields.io/badge/Phase-E1%20Baseline%20Complete-success)](reports/12_e1_baseline_results_report.md)
[![Research Only](https://img.shields.io/badge/Use-Academic%20Research%20Only-orange)](#research-integrity--disclaimer)

A leakage-controlled, end-to-end medical imaging pipeline built for MCA thesis research on **CBIS-DDSM** full-field digital mammography. The repository pairs a forensic dataset audit (resolving DICOM-to-JPEG path mismatches, missing metadata labels, and cross-split patient/image duplicates) with a reproducible PyTorch benchmarking framework comparing real-only baselines against traditional augmentation, GANs, and diffusion models on a locked real test set.

---

## Experimental Roadmap (`E1`–`E4`)

All experiments share the exact same participant-grouped, deduplicated independent real test set (`test_unique_images.csv`, `n = 441`).

| Experiment | Training Data Regime | Validation / Test Sets | Status | Report |
|---|---|---|---|---|
| **Phase 1** | Forensic Dataset Audit, Deduplication & Leakage-Free Splits | — | **Completed** | [11_research_readiness_review.md](reports/11_research_readiness_review.md) |
| **E1** | Real mammography images only (`DenseNet-121`, `512×512`) | Real-only (`val=454`, `test=441`) | **Completed** | [12_e1_baseline_results_report.md](reports/12_e1_baseline_results_report.md) |
| **E2** | Real images + traditional spatial/intensity augmentation | Real-only (`val=454`, `test=441`) | Planned | — |
| **E3** | Real images + GAN-generated synthetic mammograms | Real-only (`val=454`, `test=441`) | Planned | — |
| **E4** | Real images + Diffusion-generated synthetic mammograms | Real-only (`val=454`, `test=441`) | Planned | — |

---

## Phase 1: Dataset Audit & Leakage Remediation Highlights

Before training any model, all **3,568 case records**, **10,237 DICOM metadata records**, **6,775 series records**, and **10,237 JPEG images** were audited without altering raw files:

- **100% Exact CSV → DICOM → JPEG Mapping (`0` Unresolved):** Resolved why naive path matching returned `0` matches (repackaged `dicom_info.csv` drops `<CaseFolder>/<StudyUID>/`, renames `000000.dcm` → `1-xxx.dcm`, and raw CSV path fields contain embedded trailing `\n` characters). Multi-factor matching (`SeriesInstanceUID` + `StudyInstanceUID` + `BitsAllocated` + `meta.csv` + `PatientID` + `Laterality`) mapped all **3,568 / 3,568** full mammograms.
- **Resolution of All 566 Missing-`SeriesDescription` Records:** Combined bit depth, folder cardinality, paired cropped relationships, `meta.csv`, pixel histograms, and visual contact sheets to confirm **246** 16-bit full mammograms (for `calc_case_description_test_set.csv`) and **320** 8-bit full-resolution binary ROI masks — preventing `320` masks from leaking into classifiers.
- **Severe Leakage Exposed in Official CBIS-DDSM Splits:**
  - **31 patients** appear in both the supplied `train` (`1,248`) and `test` (`349`) splits across `1,566` unique `patient_id`s.
  - **71 pairs (`142` files)** of full mammograms are **byte-for-bit identical (`SHA-256`)** across Mass and Calcification CSVs under distinct `SeriesInstanceUID`s, and **29 identical mammogram pairs cross the official `train`/`test` boundary**.
  - **33 unique physical images** carry both benign (`0`) and malignant (`1`) lesions (`image_binary_label = max(binary_label)` with `has_mixed_binary_labels` flagged for sensitivity checks).
- **Leakage-Controlled Splits (`70% / 15% / 15%`, `seed = 42`):** Grouped strictly by `participant_id` and deduplicated to **`3,032` unique physical full mammograms** (`0` participant, patient, or `SHA-256` overlap across splits):

| Split | Participants | Unique Full Images | Benign (`0`) | Malignant (`1`) | Positive Rate |
|---|---:|---:|---:|---:|---:|
| **Train** | `1,096` (`70.0%`) | `2,137` (`70.5%`) | `1,192` | `945` | `44.22%` |
| **Validation** | `235` (`15.0%`) | `454` (`15.0%`) | `255` | `199` | `43.83%` |
| **Test (Locked)** | `235` (`15.0%`) | `441` (`14.5%`) | `238` | `203` | `46.03%` |

---

## Phase 2: E1 Real-Only Baseline Results (`DenseNet-121`)

- **Setup:** ImageNet-pretrained `DenseNet-121` (`6,954,881` params, out-of-place post-feature ReLU for Grad-CAM), aspect-ratio-preserving `LetterboxResizePad(512)` (preserving film markers and scanner borders), `BCEWithLogitsLoss(pos_weight=1.2614)`, `AdamW(lr=1e-4)`, AMP `fp16`, effective batch size `16` (`4 × 4` grad accum) on `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`1,483.63 MiB` peak VRAM).
- **Model Selection & Calibration:** Best checkpoint selected at **Epoch 15** (`val_roc_auc = 0.7988`); decision threshold **`0.2959`** calibrated strictly on validation via Youden's J, then locked for a single evaluation on `test_unique_images.csv`.

### Overall Metrics

| Split | Threshold | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC | PR-AUC | Confusion (`TN / FP / FN / TP`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Validation (`n=454`)** | `0.2959` (Youden-J) | `0.7269` | `0.6761` | `0.7236` | `0.7294` | `0.6990` | **0.7988** | **0.7671** | `186 / 69 / 55 / 144` |
| **Validation (`n=454`)** | `0.5000` (Default) | `0.7203` | `0.7000` | `0.6332` | `0.7882` | `0.6649` | `0.7988` | `0.7671` | `201 / 54 / 73 / 126` |
| **Test (`n=441`)** | `0.2959` (Locked) | `0.6871` | `0.6471` | `0.7044` | `0.6723` | `0.6745` | **0.7662** | **0.7458** | `160 / 78 / 60 / 143` |
| **Test (`n=441`)** | `0.5000` (Default) | `0.6848` | `0.6702` | `0.6207` | `0.7395` | `0.6445` | `0.7662` | `0.7458` | `176 / 62 / 77 / 126` |

### Independent Test Subgroup Highlights (`threshold = 0.2959`)

| Subgroup | Cohort | `n` (`pos / neg`) | Sensitivity | Specificity | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| **View** | `CC` / `MLO` | `208` / `233` | `0.7172` / `0.6923` | `0.6697` / `0.6744` | `0.7579` / `0.7772` | `0.7605` / `0.7366` |
| **Lesion Type** | `mass` / `calcification` | `227` / `201` | `0.7156` / `0.6941` | `0.6949` / `0.6466` | `0.7776` / `0.7537` | `0.7797` / `0.6997` |
| **Breast Density** | `1` / `2` / `3` / `4` | `63` / `184` / `125` / `69` | `0.750` / `0.695` / `0.758` / `0.600` | `0.791` / `0.686` / `0.661` / `0.500` | `0.792` / `0.771` / `0.801` / `0.643` | `0.614` / `0.743` / `0.809` / `0.724` |
| **Clean Labels** | `has_mixed_binary_labels=False` | `437` (`199 / 238`) | `0.7085` | `0.6723` | `0.7669` | `0.7440` |

### Diagnostic Curves & Grad-CAM Explainability

| Training Dynamics | Test ROC Curve | Test Confusion Matrix |
|---|---|---|
| ![Training Curves](results/e1_densenet121/plots/training_curves.png) | ![Test ROC Curve](results/e1_densenet121/plots/roc_curve_test.png) | ![Test Confusion Matrix](results/e1_densenet121/plots/confusion_matrix_test.png) |

![Representative Grad-CAM Visualization](results/e1_densenet121/gradcam/test/TP_IMG_ae2330ff93ab.png)

- **Key Baseline Takeaways for `E2`–`E4`:** Without augmentation (`E1`), training loss drops to `0.0655` while validation loss rises after Epoch 4 (`0.6258` → `0.9453`), and Grad-CAM reveals occasional spurious attention to uncropped bright scanned film borders and radiopaque markers alongside breast parenchyma. Performance is weakest in extremely dense breasts (`density = 4`: `0.6429` AUC) and subtle calcifications (`0.7537` AUC).

---

## Process & System Architecture

The system enforces a strict **two-stage leakage-controlled architecture**: raw medical records are first audited, deduplicated, and partitioned at the participant level before any model or generative pipeline touches the images.

### 1. End-to-End Data Audit & Leakage-Control Pipeline

```mermaid
flowchart TD
    RAW["Raw CBIS-DDSM Data (4 Case CSVs: 3,568 rows | dicom_info.csv: 10,237 | meta.csv: 6,775 | raw/jpeg: 10,237)"]
    MAP["Exact Multi-Factor Mapping (verify_paths.py + verify_image_mapping.py: SeriesUID, StudyUID, BitsAllocated, meta.csv)"]
    QA["Visual & Pixel Audit (inspect_images.py: Pillow decode, SHA-256, midtone_frac, 6 contact sheets)"]
    LBL["Label & Conflict Audit (inspect_labels.py: 3-class to binary 0/1, 33 mixed-label physical images flagged)"]
    LEAK["Leakage Audit (leakage_audit.py: 31 cross-split patients, 71 SHA-256 pairs, 1,566 participant clusters)"]
    MAN["Verified Manifests (build_manifest.py: 3,568 case rows + 3,032 unique physical images)"]
    SPL["Participant-Grouped Stratified Splits (create_splits.py, seed=42: 70% Train / 15% Val / 15% Test)"]
    VAL["Automated Gate (validate_dataset.py: 10/10 integrity & zero-leakage checks)"]

    RAW --> MAP --> QA --> LBL --> LEAK --> MAN --> SPL --> VAL
```

### 2. Model Training, Calibration & Experimental Comparison Flow (`E1`–`E4`)

```mermaid
flowchart LR
    TR["train_unique_images.csv (2,137 real images)"]
    VA["val_unique_images.csv (454 real images)"]
    TE["test_unique_images.csv (441 real images - Locked)"]

    PP["Deterministic Preprocessing (LetterboxResizePad 512 + 3ch RGB + ImageNet Norm)"]
    DL["Leakage-Guarded DataLoader (mammogram_dataset.py)"]

    E1["E1: Real-Only DenseNet-121 (BCEWithLogits + pos_weight=1.2614, AMP fp16)"]
    E2["E2: Real + Traditional Augmentation (Planned)"]
    E3["E3: Real + GAN Synthetic (Planned)"]
    E4["E4: Real + Diffusion Synthetic (Planned)"]

    CKPT["Best Checkpoint (Epoch 15, val_roc_auc=0.7988)"]
    CAL["Val-Only Threshold Calibration (Youden-J = 0.2959)"]
    EVAL["Single Locked Test Evaluation + Subgroup Metrics"]
    CAM["Grad-CAM Explainability (TP / TN / FP / FN panels)"]

    TR --> DL --> PP
    PP --> E1
    PP -.-> E2
    PP -.-> E3
    PP -.-> E4
    VA --> DL
    E1 --> CKPT --> CAL
    VA --> CAL
    TE --> EVAL
    CAL --> EVAL --> CAM
```

### 3. Architectural Layer Summary

| Stage | Module(s) | Core Responsibility | Output / Guardrail |
|---|---|---|---|
| **Path & Metadata Resolution** | [verify_paths.py](src/audit/verify_paths.py), [verify_image_mapping.py](src/audit/verify_image_mapping.py) | Resolves CSV-to-DICOM-to-JPEG mapping and classifies missing `SeriesDescription` rows | `0` unresolved records (`3,568 / 3,568` mapped) |
| **Pixel & Leakage Auditing** | [inspect_images.py](src/audit/inspect_images.py), [inspect_labels.py](src/audit/inspect_labels.py), [leakage_audit.py](src/audit/leakage_audit.py) | Computes `SHA-256`, pixel stats, label conflicts, and participant Union-Find clusters | Exposes `31` overlapping patients & `29` cross-split duplicates |
| **Manifests & Splits** | [build_manifest.py](src/preprocessing/build_manifest.py), [create_splits.py](src/preprocessing/create_splits.py), [validate_dataset.py](src/audit/validate_dataset.py) | Deduplicates physical images and enforces `0` participant/hash leakage across splits | `train_unique_images.csv`, `val_unique_images.csv`, `test_unique_images.csv` |
| **Preprocessing & Dataset** | [mammogram_transforms.py](src/preprocessing/mammogram_transforms.py), [mammogram_dataset.py](src/datasets/mammogram_dataset.py) | Preserves aspect ratio (`512×512` letterbox), refuses `*_cases.csv`, checks file/label validity | No silent image skipping; identical transforms across splits |
| **Modeling & Training** | [classifiers.py](src/models/classifiers.py), [factory.py](src/models/factory.py), [trainer.py](src/training/trainer.py) | Configurable backbone registry (`DenseNet121`), `pos_weight` BCE, AMP, early stopping | Reproducible checkpointing (`seed=42`) & VRAM-safe training |
| **Evaluation & Grad-CAM** | [metrics.py](src/evaluation/metrics.py), [evaluator.py](src/evaluation/evaluator.py), [gradcam.py](src/explainability/gradcam.py) | Calibrates threshold strictly on `val`, runs one-shot `test` eval, computes subgroups & CAMs | Prediction CSVs, ROC/PR/CM plots & TP/TN/FP/FN overlays |

---

## Repository Structure

```text
Breast-Cancer-GenAI/
├── data/
│   ├── raw/
│   │   ├── csv/                       # Original untouched CBIS-DDSM CSVs
│   │   └── jpeg/                      # Original untouched 10,237 JPEG files across 6,774 folders
│   └── processed/
│       ├── manifests/                 # Verified case-level & unique-image manifests
│       ├── splits/                    # Leakage-controlled 70/15/15 participant-grouped splits
│       ├── cache/letterbox_512/       # Deterministic 512x512 letterboxed lossless PNG cache
│       └── reports/                   # Machine-readable CSV audit & validation reports
├── src/
│   ├── audit/                         # Phases 1–5 & 8 audit and automated validation scripts
│   ├── config/                        # Typed experiment dataclasses (E1ExperimentConfig)
│   ├── datasets/                      # Leakage-guarded PyTorch Dataset & DataLoader builders
│   ├── evaluation/                    # Metrics, val-only calibration, subgroups & plots
│   ├── explainability/                # Grad-CAM hook engine & TP/TN/FP/FN visualizations
│   ├── models/                        # Configurable classifier registry (DenseNet121, ResNet50, EfficientNetB0)
│   ├── pipelines/                     # CLI orchestration (`smoke_test`, `train`, `evaluate_test`)
│   ├── preprocessing/                 # Manifest/split builders & aspect-ratio-preserving transforms
│   ├── training/                      # BCEWithLogits trainer, AMP, early stopping & smoke test
│   └── utils/                         # Shared config, path parsing, I/O & reproducibility helpers
├── results/e1_densenet121/            # Checkpoints, metrics JSONs, prediction CSVs, plots & Grad-CAMs
├── reports/
│   ├── contact_sheets/                # Visual inspection contact sheets
│   └── *.md                           # Phase-by-phase technical & readiness reports (01–12)
├── logs/                              # Timestamped execution logs
├── tests/                             # Automated pytest integrity & E1 pipeline tests (10/10 passing)
├── requirements.txt
└── README.md
```

---

## Quickstart & Reproducible Execution

### 1. Environment Setup

- **Windows (Audit + CPU Fallback):** Tested on Python `3.14.6`. Note that Windows 11 Smart App Control may block unsigned PyTorch CUDA DLLs (`WinError 4551`); standard PyPI `torch==2.12.1` runs on CPU fallback.
- **WSL2 Ubuntu (Recommended for NVIDIA GPU Training):** Tested on `Ubuntu` WSL2 with `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, and `NVIDIA GeForce RTX 3050 4GB Laptop GPU`.

```bash
pip install -r requirements.txt
```

### 2. Phase 1 — Dataset Audit, Manifests, Splits & Validation

```bash
python -m src.audit.audit_project
python -m src.audit.verify_paths
python -m src.audit.verify_image_mapping
python -m src.audit.inspect_images
python -m src.audit.inspect_labels
python -m src.audit.leakage_audit
python -m src.preprocessing.build_manifest
python -m src.preprocessing.create_splits
python -m src.audit.validate_dataset
```

### 3. Phase 2 — E1 Baseline (`smoke_test` → `train` → `evaluate_test`)

```bash
# 1. Validate splits, check memory/GPU, and run 2-batch + Grad-CAM smoke test
python -m src.pipelines.run_e1_baseline --mode smoke_test --verify-decode-all

# 2. Build deterministic 512x512 cache, train DenseNet-121, and calibrate threshold on val
python -m src.pipelines.run_e1_baseline --mode train --prepare-cache

# 3. Single locked-threshold evaluation on independent test set + test Grad-CAMs
python -m src.pipelines.run_e1_baseline --mode evaluate_test --prepare-cache
```

### 4. Automated Test Suite

```bash
python -m pytest -v
```

---

## Technical Reports Index

| Report | Topic |
|---|---|
| [01_project_audit_report.md](reports/01_project_audit_report.md) | Repository, environment & legacy script audit |
| [02_path_mapping_diagnosis.md](reports/02_path_mapping_diagnosis.md) | Diagnosis of legacy zero-match DICOM path normalization bug |
| [02_exact_image_mapping_report.md](reports/02_exact_image_mapping_report.md) | Multi-factor CSV → DICOM → Metadata → JPEG verification |
| [03_missing_series_description_report.md](reports/03_missing_series_description_report.md) | Classification of all `566` missing-`SeriesDescription` records |
| [04_image_quality_report.md](reports/04_image_quality_report.md) | Full `10,237`-JPEG decode, pixel stats, hashes & contact sheets |
| [05_label_validation_report.md](reports/05_label_validation_report.md) | Pathology validation & multi-abnormality label conflict analysis |
| [06_patient_participant_leakage_report.md](reports/06_patient_participant_leakage_report.md) | Patient/participant overlap & HIPAA de-identification audit |
| [07_duplicate_image_report.md](reports/07_duplicate_image_report.md) | Cross-split `SHA-256` duplicate full-mammogram investigation |
| [08_manifest_summary.md](reports/08_manifest_summary.md) | Case-level & unique physical-image manifest summary |
| [09_leakage_controlled_splits_report.md](reports/09_leakage_controlled_splits_report.md) | Participant-grouped `70/15/15` split verification |
| [10_automated_validation_report.md](reports/10_automated_validation_report.md) | `10 / 10` automated integrity checks ([CSV](data/processed/reports/dataset_validation_report.csv)) |
| [11_research_readiness_review.md](reports/11_research_readiness_review.md) | Independent research-readiness sign-off & unresolved issues |
| [12_e1_baseline_results_report.md](reports/12_e1_baseline_results_report.md) | Phase 2 (`E1`) DenseNet-121 baseline evaluation & Grad-CAM report |

---

## Research Integrity & Disclaimer

- **Non-Clinical Academic Research:** This codebase and its models are strictly for academic research on historical digitized mammograms (CBIS-DDSM) and must **not** be used for clinical diagnosis or patient care.
- **Data Handling:** Original raw CBIS-DDSM CSVs and JPEGs (`data/raw/`) are never modified. The `test_unique_images.csv` split remains isolated from model selection, threshold calibration, and future synthetic data generation (`E3`–`E4`).
