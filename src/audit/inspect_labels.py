"""Task 4: Pathology Label Validation Script.

Audits pathology values, whitespace/casing, missingness, binary_label mapping,
image-level label conflicts (multiple abnormalities per full mammogram), and
patient-level label conflicts without modifying or discarding records.
"""

from __future__ import annotations

import pandas as pd

from src.utils.config import (
    PATHOLOGY_TO_BINARY,
    PROCESSED_REPORTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    ensure_output_dirs,
    setup_logger,
)
from src.utils.io import load_all_case_csvs, write_text_report

LOGGER = setup_logger("inspect_labels", "phase4_inspect_labels.log")


def main() -> None:
    """Validate pathology labels and analyze abnormality/image/patient label conflicts."""
    ensure_output_dirs()
    LOGGER.info("Starting Task 4: Pathology Label Validation")

    cases = load_all_case_csvs()
    qa_df = pd.read_csv(PROCESSED_REPORTS_DIR / "image_quality_audit.csv")
    mapping_df = pd.read_csv(PROCESSED_REPORTS_DIR / "case_image_mapping.csv")

    # Attach SHA-256 of the full mammogram JPEG to every case row
    sha_by_series = (
        qa_df.drop_duplicates("SeriesInstanceUID")
        .set_index("SeriesInstanceUID")["sha256"]
        .to_dict()
    )
    cases["full_sha256"] = cases["img_series_uid"].map(sha_by_series)

    # Raw pathology integrity checks
    raw_series = cases["pathology"]
    missing_count = int(raw_series.isna().sum())
    ws_anomalies = int((raw_series.astype(str) != raw_series.astype(str).str.strip()).sum())
    unique_raw = raw_series.value_counts(dropna=False).to_dict()

    cases["pathology_clean"] = raw_series.astype(str).str.strip()
    unexpected_vals = sorted(set(cases["pathology_clean"]) - set(PATHOLOGY_TO_BINARY))
    cases["binary_label"] = cases["pathology_clean"].map(PATHOLOGY_TO_BINARY)
    unmapped_count = int(cases["binary_label"].isna().sum())

    # Summary by dataset_key & pathology
    summary_df = (
        cases.groupby(["dataset_key", "original_split", "dataset_type", "pathology", "binary_label"], dropna=False)
        .size()
        .reset_index(name="case_count")
    )
    summary_csv = PROCESSED_REPORTS_DIR / "label_validation_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Check image-level (SeriesInstanceUID AND SHA-256 physical image) label conflicts!
    uid_stats = (
        cases.groupby("img_series_uid")
        .agg(
            patient_id=("patient_id", "first"),
            dataset_keys=("dataset_key", lambda s: ",".join(sorted(set(s)))),
            case_count=("case_id", "count"),
            unique_raw_pathology=("pathology_clean", lambda s: ",".join(sorted(set(s)))),
            n_unique_raw=("pathology_clean", "nunique"),
            unique_binary=("binary_label", lambda s: ",".join(str(x) for x in sorted(set(s)))),
            n_unique_binary=("binary_label", "nunique"),
        )
        .reset_index()
    )
    uid_conflicts = uid_stats[uid_stats["n_unique_raw"] > 1].copy()

    sha_stats = (
        cases.groupby("full_sha256")
        .agg(
            patient_ids=("patient_id", lambda s: ",".join(sorted(set(s)))),
            dataset_keys=("dataset_key", lambda s: ",".join(sorted(set(s)))),
            series_uids=("img_series_uid", lambda s: ",".join(sorted(set(s)))),
            n_series_uids=("img_series_uid", "nunique"),
            case_count=("case_id", "count"),
            unique_raw_pathology=("pathology_clean", lambda s: ",".join(sorted(set(s)))),
            n_unique_raw=("pathology_clean", "nunique"),
            unique_binary=("binary_label", lambda s: ",".join(str(x) for x in sorted(set(s)))),
            n_unique_binary=("binary_label", "nunique"),
        )
        .reset_index()
    )
    sha_conflicts = sha_stats[sha_stats["n_unique_raw"] > 1].copy()
    sha_binary_conflicts = sha_stats[sha_stats["n_unique_binary"] > 1].copy()
    uid_binary_conflicts = uid_stats[uid_stats["n_unique_binary"] > 1].copy()

    img_conflicts_csv = PROCESSED_REPORTS_DIR / "image_level_label_conflicts.csv"
    sha_conflicts.to_csv(img_conflicts_csv, index=False)

    # Patient-level conflicts
    pat_stats = (
        cases.groupby("patient_id")
        .agg(
            case_count=("case_id", "count"),
            unique_full_images=("img_series_uid", "nunique"),
            unique_physical_sha256=("full_sha256", "nunique"),
            dataset_keys=("dataset_key", lambda s: ",".join(sorted(set(s)))),
            unique_raw_pathology=("pathology_clean", lambda s: ",".join(sorted(set(s)))),
            n_unique_raw=("pathology_clean", "nunique"),
            unique_binary=("binary_label", lambda s: ",".join(str(x) for x in sorted(set(s)))),
            n_unique_binary=("binary_label", "nunique"),
        )
        .reset_index()
    )
    pat_raw_conflicts = pat_stats[pat_stats["n_unique_raw"] > 1].copy()
    pat_binary_conflicts = pat_stats[pat_stats["n_unique_binary"] > 1].copy()

    pat_conflicts_csv = PROCESSED_REPORTS_DIR / "patient_level_label_conflicts.csv"
    pat_raw_conflicts.to_csv(pat_conflicts_csv, index=False)

    # Binary totals across all 3,568 cases and across 3,103 unique SeriesInstanceUIDs
    bin_counts = cases["binary_label"].value_counts().to_dict()

    lines = [
        "# Phase 4 — Pathology Label Validation Report",
        "",
        "## 1. Raw Pathology Integrity Checks",
        "",
        f"- **Total Case Records Checked:** `{len(cases):,}`",
        f"- **Missing `pathology` Values:** `{missing_count}`",
        f"- **Leading/Trailing Whitespace Anomalies:** `{ws_anomalies}`",
        f"- **Unexpected Pathology Strings:** `{unexpected_vals}`",
        f"- **Unmapped `binary_label` Records:** `{unmapped_count}`",
        "",
        "### Unique Raw `pathology` Counts",
        "",
    ]
    for k, v in unique_raw.items():
        lines.append(f"- `{k}`: `{v:,}`")

    lines.extend(
        [
            "",
            "## 2. Binary Mapping Specification & Justification",
            "",
            "| Original `pathology` | `binary_label` | Clinical / Research Rationale |",
            "|---|---:|---|",
            "| `MALIGNANT` | `1` | Biopsy-confirmed malignant breast lesion (positive class). |",
            "| `BENIGN` | `0` | Biopsy/workup-confirmed benign lesion after callback (negative class). |",
            "| `BENIGN_WITHOUT_CALLBACK` | `0` | Screening-assessed benign finding not requiring recall (negative class). |",
            "",
            f"- **Combined Binary Counts (Case/Abnormality Level, n={len(cases):,}):** `0 (Benign)` = `{bin_counts.get(0, 0):,}`, `1 (Malignant)` = `{bin_counts.get(1, 0):,}`",
            "",
            "## 3. Dataset-by-Pathology Breakdown",
            "",
            "| Dataset | Split | Type | Pathology | Binary | Cases |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| `{r['dataset_key']}` | `{r['original_split']}` | `{r['dataset_type']}` | "
            f"`{r['pathology']}` | {int(r['binary_label'])} | {int(r['case_count']):,} |"
        )

    lines.extend(
        [
            "",
            "## 4. Multi-Abnormality & Conflicting Label Audit (Image vs Patient Level)",
            "",
            f"- **Unique `img_series_uid` with >1 Abnormality Row:** `{(uid_stats['case_count'] > 1).sum():,}` (out of `{len(uid_stats):,}`)",
            f"- **Unique `img_series_uid` with Mixed Raw Pathology:** `{len(uid_conflicts)}`",
            f"- **Unique `img_series_uid` with Mixed Binary Label (0 and 1 on same image):** `{len(uid_binary_conflicts)}`",
            f"- **Physical SHA-256 Full Mammograms with Mixed Raw Pathology:** `{len(sha_conflicts)}`",
            f"- **Physical SHA-256 Full Mammograms with Mixed Binary Label (0 and 1 on same physical mammogram!):** `{len(sha_binary_conflicts)}`",
            f"- **Patients (`patient_id`) with Multiple Cases:** `{(pat_stats['case_count'] > 1).sum():,}` (out of `{len(pat_stats):,}`)",
            f"- **Patients with Mixed Raw Pathology:** `{len(pat_raw_conflicts)}`",
            f"- **Patients with Mixed Binary Label (`0` and `1` across abnormalities/breasts):** `{len(pat_binary_conflicts)}`",
            "",
            "### Critical Research Handling Rule for Image-Level vs Abnormality-Level Classification",
            "",
            "- CBIS-DDSM CSVs are **abnormality-level** (`abnormality id`), not full-image-level: multiple abnormalities can point to the exact same full mammogram (`img_series_uid` or identical physical `sha256`).",
            "- When an image contains both a malignant abnormality (`1`) and a benign abnormality (`0`), **full-image classification cannot treat the two rows as independent samples across splits or duplicate conflicting labels silently**.",
            "- Therefore, the manifest preserves every abnormality row with its exact `pathology` and `binary_label`, and also records `image_max_binary_label` / `has_mixed_binary_labels_on_image` so downstream full-mammogram models (E1–E4) can aggregate cleanly at image level (`max(binary_label)`) and never leak multi-abnormality images across splits.",
            "",
        ]
    )

    if not sha_binary_conflicts.empty:
        lines.extend(["### Physical Mammograms with Both Benign (`0`) and Malignant (`1`) Findings", ""])
        for _, r in sha_binary_conflicts.head(25).iterrows():
            lines.append(
                f"- Patients=`{r['patient_ids']}`, Datasets=`{r['dataset_keys']}`, "
                f"Cases={r['case_count']}, Raw=`{r['unique_raw_pathology']}`"
            )
        if len(sha_binary_conflicts) > 25:
            lines.append(f"- ... and {len(sha_binary_conflicts) - 25} more (see CSV).")

    lines.extend(
        [
            "",
            f"- Summary CSV: `{summary_csv.relative_to(PROJECT_ROOT).as_posix()}`",
            f"- Physical image conflict CSV: `{img_conflicts_csv.relative_to(PROJECT_ROOT).as_posix()}`",
            f"- Patient conflict CSV: `{pat_conflicts_csv.relative_to(PROJECT_ROOT).as_posix()}`",
        ]
    )

    write_text_report(REPORTS_DIR / "05_label_validation_report.md", "\n".join(lines) + "\n")
    LOGGER.info(
        "Label validation complete: cases=%d, uid_bin_conflicts=%d, sha_bin_conflicts=%d, pat_bin_conflicts=%d",
        len(cases),
        len(uid_binary_conflicts),
        len(sha_binary_conflicts),
        len(pat_binary_conflicts),
    )


if __name__ == "__main__":
    main()
