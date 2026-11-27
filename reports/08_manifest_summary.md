# Phase 6 — Verified Dataset Manifest Summary

- **Case-Level Manifest (`data/processed/manifests/cbis_ddsm_manifest.csv`):** `3,568` rows
- **Unique Physical Image Manifest (`data/processed/manifests/cbis_ddsm_unique_image_manifest.csv`):** `3,032` unique full mammogram JPEGs
- **Unique Participants (`participant_id`):** `1,566`
- **Verified Full Mammograms:** `3,568 / 3,568`
- **Unresolved Cases:** `0`

## Verification Status Counts (Case-Level)

- `VERIFIED`: `3,285`
- `VERIFIED_META_UID_AND_PIXEL_CONFIRMED`: `282`
- `VERIFIED_WITH_DICOM_VIEW_TAG_MISMATCH`: `1`

## Binary Label Distribution

- **Abnormality / Case Level (`n=3,568`):** Benign (`0`) = `2,111`, Malignant (`1`) = `1,457`
- **Physical Full-Mammogram Level (`n=3,032`, aggregated via `max(binary_label)`):** Benign (`0`) = `1,685`, Malignant (`1`) = `1,347` (`33` images contain both benign and malignant abnormalities)
