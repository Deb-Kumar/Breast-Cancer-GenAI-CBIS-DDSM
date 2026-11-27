# 12 — Phase 2 (E1): Real-Only Baseline Classification Report

- **Experiment:** `e1_densenet121_real_only`
- **Architecture:** `DenseNet121` (`ImageNet1K_V1` pretrained, `6,954,881` parameters, single binary logit)
- **Dataset Splits (Leakage-Controlled, Unique Physical Images):**
  - `train_unique_images.csv`: `2,137` (`1,192` benign, `945` malignant; `pos_weight = 1.2614`)
  - `val_unique_images.csv`: `454` (`255` benign, `199` malignant)
  - `test_unique_images.csv`: `441` (`238` benign, `203` malignant; evaluated once after locking checkpoint & threshold)
- **Runtime Environment (WSL2 Ubuntu):** `NVIDIA GeForce RTX 3050 4GB Laptop GPU` (`4,095.56 MiB` VRAM, PyTorch `2.14.1+cu126`, AMP `fp16`), `batch_size=4`, `grad_accum_steps=4`, `peak_vram_allocated_mib = 1,483.63 MiB`, `seed = 42`.

---

## 1. Training Summary

- **Best Epoch:** `15 / 20` (early stopping patience `5` on `val_roc_auc`)
- **Best Validation Discrimination:** `val_roc_auc = 0.7988`, `val_pr_auc = 0.7671`
- **Validation-Calibrated Decision Threshold (Youden's J):** `0.2958984375`
- **Training Curves:** [training_curves.png](file:///d:/Breast-Cancer-GenAI/results/e1_densenet121/plots/training_curves.png), [training_history.csv](file:///d:/Breast-Cancer-GenAI/results/e1_densenet121/training_history.csv)

---

## 2. Overall Validation & Independent Test Results

| Split | Threshold | Accuracy | Precision | Sensitivity (Recall) | Specificity | F1 | ROC-AUC | PR-AUC | Confusion (`TN / FP / FN / TP`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Val (`n=454`)** | `0.2959` (Youden-J) | `0.7269` | `0.6761` | `0.7236` | `0.7294` | `0.6990` | `0.7988` | `0.7671` | `186 / 69 / 55 / 144` |
| **Val (`n=454`)** | `0.5000` (Default) | `0.7203` | `0.7000` | `0.6332` | `0.7882` | `0.6649` | `0.7988` | `0.7671` | `201 / 54 / 73 / 126` |
| **Test (`n=441`)** | `0.2959` (Locked) | `0.6871` | `0.6471` | `0.7044` | `0.6723` | `0.6745` | `0.7662` | `0.7458` | `160 / 78 / 60 / 143` |
| **Test (`n=441`)** | `0.5000` (Default) | `0.6848` | `0.6702` | `0.6207` | `0.7395` | `0.6445` | `0.7662` | `0.7458` | `176 / 62 / 77 / 126` |

---

## 3. Independent Test Set Subgroup Breakdown (`threshold = 0.2959`)

| Subgroup | Value | `n` (`pos / neg`) | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `image_view` | `CC` | `208` (`99 / 109`) | `0.6923` | `0.7172` | `0.6697` | `0.6893` | `0.7579` | `0.7605` |
| `image_view` | `MLO` | `233` (`104 / 129`) | `0.6824` | `0.6923` | `0.6744` | `0.6606` | `0.7772` | `0.7366` |
| `laterality` | `LEFT` | `224` (`116 / 108`) | `0.6875` | `0.6897` | `0.6852` | `0.6957` | `0.7712` | `0.8063` |
| `laterality` | `RIGHT` | `217` (`87 / 130`) | `0.6866` | `0.7241` | `0.6615` | `0.6495` | `0.7696` | `0.6940` |
| `dataset_types` | `mass` | `227` (`109 / 118`) | `0.7048` | `0.7156` | `0.6949` | `0.6996` | `0.7776` | `0.7797` |
| `dataset_types` | `calcification` | `201` (`85 / 116`) | `0.6667` | `0.6941` | `0.6466` | `0.6378` | `0.7537` | `0.6997` |
| `dataset_types` | `calcification,mass` | `13` (`9 / 4`) | `0.6923` | `0.6667` | `0.7500` | `0.7500` | `0.7778` | `0.8985` |
| `breast_density` | `1` | `63` (`20 / 43`) | `0.7778` | `0.7500` | `0.7907` | `0.6818` | `0.7919` | `0.6137` |
| `breast_density` | `2` | `184` (`82 / 102`) | `0.6902` | `0.6951` | `0.6863` | `0.6667` | `0.7706` | `0.7425` |
| `breast_density` | `3` | `125` (`66 / 59`) | `0.7120` | `0.7576` | `0.6610` | `0.7353` | `0.8012` | `0.8089` |
| `breast_density` | `4` | `69` (`35 / 34`) | `0.5507` | `0.6000` | `0.5000` | `0.5753` | `0.6429` | `0.7235` |
| `has_mixed_binary_labels` | `False` | `437` (`199 / 238`) | `0.6888` | `0.7085` | `0.6723` | `0.6746` | `0.7669` | `0.7440` |

---

## 4. Key Research & Explainability Observations (For E2–E4 Comparison)

1. **Non-Leaky Real Baseline Established:** At `512×512` full-field resolution without data augmentation or synthetic samples, DenseNet-121 achieves `0.7662` ROC-AUC / `0.7458` PR-AUC on the strictly isolated real test set (`0` participant/hash overlap).
2. **Expected Radiological Difficulty Patterns:** Performance is stronger on `mass` (`0.7776` AUC) than subtle `calcification` (`0.7537` AUC, where microcalcifications are sub-millimeter at `512×512`), and drops substantially in extremely dense breasts (`breast_density=4`: `0.6429` AUC vs `0.7919–0.8012` for densities `1–3`).
3. **Overfitting & Border Attention Diagnosed:** `train_loss` decreased to `0.0655` while `val_loss` rose after Epoch 4 (`0.6258` → `0.9453`), and Grad-CAM panels showed occasional attention to uncropped bright scanner borders alongside breast parenchyma — providing clear baseline evidence motivating traditional augmentation (`E2`) and synthetic augmentation (`E3`, `E4`) plus validated breast foreground extraction.
4. **Disclaimer:** This is an academic research baseline on historical digitized film mammograms (CBIS-DDSM), not a clinical diagnostic system.

---

## 5. Saved Artifacts

- Checkpoint: `results/e1_densenet121/checkpoints/best_model.pt`
- Config & Environment: `results/e1_densenet121/run_config.json`, `run_config.yaml`, `environment.json`, `smoke_test_report.json`
- Logs & Curves: `logs/e1_densenet121.log`, `results/e1_densenet121/training_history.csv`, `results/e1_densenet121/plots/training_curves.png`
- Predictions & Metrics: `predictions_val.csv`, `metrics_val.json`, `subgroups_val.csv`, `predictions_test.csv`, `metrics_test.json`, `subgroups_test.csv`
- Evaluation Plots: `results/e1_densenet121/plots/confusion_matrix_*.png`, `roc_curve_*.png`, `pr_curve_*.png`
- Grad-CAM Panels: `results/e1_densenet121/gradcam/val/` and `results/e1_densenet121/gradcam/test/`
