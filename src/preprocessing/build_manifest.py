"""Task 6: Build Reliable, Verified CBIS-DDSM Dataset Manifests.

Produces:
1. data/processed/manifests/cbis_ddsm_manifest.csv (abnormality-level, all 3,568 cases)
2. data/processed/manifests/cbis_ddsm_unique_image_manifest.csv (physical image-level, 3,032 unique SHA-256 full mammograms)

Only uses fields verified across Phases 2-5. Preserves original pathology and
raw paths unchanged; records explicit statuses for every verification signal.
"""

from __future__ import annotations

import pandas as pd

from src.utils.config import (
    MANIFESTS_DIR,
    PATHOLOGY_TO_BINARY,
    PROCESSED_REPORTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    ensure_output_dirs,
    setup_logger,
)
from src.utils.io import load_all_case_csvs, write_text_report

LOGGER = setup_logger("build_manifest", "phase6_build_manifest.log")


def main() -> None:
    """Assemble and save verified abnormality-level and unique-image-level manifests."""
    ensure_output_dirs()
    LOGGER.info("Starting Task 6: Building Reliable CBIS-DDSM Manifests")

    cases = load_all_case_csvs()
    mapping_df = pd.read_csv(PROCESSED_REPORTS_DIR / "case_image_mapping.csv")
    qa_df = pd.read_csv(PROCESSED_REPORTS_DIR / "image_quality_audit.csv")
    cluster_df = pd.read_csv(PROCESSED_REPORTS_DIR / "leakage_participant_clusters.csv")

    # Join participant_id cluster
    pid_to_participant = cluster_df.set_index("patient_id")["participant_id"].to_dict()

    # Join QA metrics by SeriesInstanceUID (full mammogram folders have 1 image each)
    qa_full = (
        qa_df[qa_df["meta_series_description"] == "full mammogram images"]
        .drop_duplicates("SeriesInstanceUID")
        .set_index("SeriesInstanceUID")
    )

    merged = cases.merge(
        mapping_df[
            [
                "case_id",
                "laterality_dicom",
                "laterality_match",
                "view_dicom",
                "view_match",
                "dicom_study_uid",
                "dicom_folder_uid",
                "study_uid_match",
                "patient_id_match",
                "dicom_file_path",
                "jpeg_path",
                "jpeg_exists",
                "image_width",
                "image_height",
                "image_mode",
                "bits_allocated",
                "series_description",
                "meta_series_description",
                "verified_image_type",
                "mapping_status",
                "mapping_evidence",
                "verification_status",
                "cropped_jpeg_path",
                "cropped_mapping_status",
                "roi_jpeg_path",
                "roi_mapping_status",
            ]
        ],
        on="case_id",
        how="left",
        validate="one_to_one",
    )

    merged["participant_id"] = merged["patient_id"].map(pid_to_participant)
    merged["pathology_clean"] = merged["pathology"].astype(str).str.strip()
    merged["binary_label"] = merged["pathology_clean"].map(PATHOLOGY_TO_BINARY).astype(int)

    # Attach QA pixel verification & hashes
    merged["sop_instance_uid"] = merged["dicom_folder_uid"].map(qa_full["SOPInstanceUID"])
    merged["jpeg_sha256"] = merged["dicom_folder_uid"].map(qa_full["sha256"])
    merged["jpeg_dhash"] = merged["dicom_folder_uid"].map(qa_full["dhash"])
    merged["jpeg_readable"] = merged["dicom_folder_uid"].map(qa_full["readable"]).fillna(False)
    merged["midtone_frac"] = merged["dicom_folder_uid"].map(qa_full["midtone_frac"])
    merged["is_binary_mask_like"] = (
        merged["dicom_folder_uid"].map(qa_full["is_binary_mask_like"]).fillna(True)
    )
    merged["is_blank_or_constant"] = (
        merged["dicom_folder_uid"].map(qa_full["is_blank_or_constant"]).fillna(True)
    )

    # Upgrade missing-SeriesDescription verification_status after Phase 3 pixel confirmation
    def finalize_verification_status(row: pd.Series) -> str:
        if (
            row["verified_image_type"] == "full_mammogram"
            and bool(row["jpeg_exists"])
            and bool(row["jpeg_readable"])
            and not bool(row["is_binary_mask_like"])
            and not bool(row["is_blank_or_constant"])
        ):
            if row["mapping_status"] == "VERIFIED_MULTI_EVIDENCE":
                return "VERIFIED_META_UID_AND_PIXEL_CONFIRMED"
            if row["view_match"] is False:
                return "VERIFIED_WITH_DICOM_VIEW_TAG_MISMATCH"
            return "VERIFIED"
        return "UNRESOLVED"

    merged["verification_status"] = merged.apply(finalize_verification_status, axis=1)
    merged["view_mismatch_flag"] = merged["view_match"] == False  # noqa: E712

    # Compute physical image-level (SHA-256) multi-abnormality aggregation fields
    sha_group = merged.groupby("jpeg_sha256")
    merged["physical_image_abnormality_count"] = merged["jpeg_sha256"].map(
        sha_group["case_id"].count()
    )
    merged["physical_image_max_binary_label"] = merged["jpeg_sha256"].map(
        sha_group["binary_label"].max()
    )
    merged["physical_image_has_mixed_binary_labels"] = merged["jpeg_sha256"].map(
        sha_group["binary_label"].nunique() > 1
    )

    manifest_cols = [
        "case_id",
        "patient_id",
        "participant_id",
        "dataset_type",
        "original_split",
        "source_csv",
        "abnormality id",
        "abnormality type",
        "pathology",
        "binary_label",
        "breast_density_canonical",
        "laterality_norm",
        "view_norm",
        "assessment",
        "subtlety",
        "img_cleaned_path",
        "dicom_study_uid",
        "dicom_folder_uid",
        "sop_instance_uid",
        "dicom_file_path",
        "jpeg_path",
        "jpeg_sha256",
        "jpeg_dhash",
        "jpeg_exists",
        "jpeg_readable",
        "image_width",
        "image_height",
        "image_mode",
        "bits_allocated",
        "midtone_frac",
        "is_binary_mask_like",
        "is_blank_or_constant",
        "series_description",
        "meta_series_description",
        "verified_image_type",
        "mapping_status",
        "mapping_evidence",
        "verification_status",
        "view_mismatch_flag",
        "physical_image_abnormality_count",
        "physical_image_max_binary_label",
        "physical_image_has_mixed_binary_labels",
        "cropped_jpeg_path",
        "cropped_mapping_status",
        "roi_jpeg_path",
        "roi_mapping_status",
    ]
    manifest = merged[manifest_cols].rename(
        columns={
            "abnormality id": "abnormality_id",
            "abnormality type": "abnormality_type",
            "breast_density_canonical": "breast_density",
            "laterality_norm": "laterality",
            "view_norm": "image_view",
            "img_cleaned_path": "original_dicom_path",
        }
    )

    manifest_path = MANIFESTS_DIR / "cbis_ddsm_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    # Also emit deduplicated physical-image-level manifest (one row per unique jpeg_sha256)
    unique_rows: list[dict[str, object]] = []
    for sha, grp in manifest.groupby("jpeg_sha256", sort=True):
        # Deterministic primary row selection
        grp_sorted = grp.sort_values("case_id")
        primary = grp_sorted.iloc[0]
        unique_rows.append(
            {
                "image_id": f"IMG_{sha[:12]}",
                "jpeg_sha256": sha,
                "patient_id": primary["patient_id"],
                "participant_id": primary["participant_id"],
                "jpeg_path": primary["jpeg_path"],
                "dicom_folder_uids": ";".join(sorted(grp_sorted["dicom_folder_uid"].unique())),
                "case_ids": ";".join(grp_sorted["case_id"].tolist()),
                "dataset_types": ",".join(sorted(grp_sorted["dataset_type"].unique())),
                "original_splits": ",".join(sorted(grp_sorted["original_split"].unique())),
                "laterality": primary["laterality"],
                "image_view": primary["image_view"],
                "breast_density": primary["breast_density"],
                "image_width": primary["image_width"],
                "image_height": primary["image_height"],
                "abnormality_count": len(grp_sorted),
                "pathologies": ",".join(sorted(grp_sorted["pathology"].unique())),
                "image_binary_label": int(grp_sorted["binary_label"].max()),
                "has_mixed_binary_labels": bool(grp_sorted["binary_label"].nunique() > 1),
                "verified_image_type": primary["verified_image_type"],
                "verification_status": (
                    "VERIFIED_MIXED_IMAGE_LABELS"
                    if grp_sorted["binary_label"].nunique() > 1
                    else primary["verification_status"]
                ),
            }
        )
    unique_df = pd.DataFrame(unique_rows)
    unique_manifest_path = MANIFESTS_DIR / "cbis_ddsm_unique_image_manifest.csv"
    unique_df.to_csv(unique_manifest_path, index=False)

    # Write brief manifest summary report
    rep = [
        "# Phase 6 — Verified Dataset Manifest Summary",
        "",
        f"- **Case-Level Manifest (`{manifest_path.relative_to(PROJECT_ROOT).as_posix()}`):** `{len(manifest):,}` rows",
        f"- **Unique Physical Image Manifest (`{unique_manifest_path.relative_to(PROJECT_ROOT).as_posix()}`):** `{len(unique_df):,}` unique full mammogram JPEGs",
        f"- **Unique Participants (`participant_id`):** `{manifest['participant_id'].nunique():,}`",
        f"- **Verified Full Mammograms:** `{(manifest['verified_image_type'] == 'full_mammogram').sum():,} / {len(manifest):,}`",
        f"- **Unresolved Cases:** `{(manifest['verified_image_type'] == 'UNRESOLVED').sum()}`",
        "",
        "## Verification Status Counts (Case-Level)",
        "",
    ]
    for status, cnt in manifest["verification_status"].value_counts().items():
        rep.append(f"- `{status}`: `{cnt:,}`")

    rep.extend(
        [
            "",
            "## Binary Label Distribution",
            "",
            f"- **Abnormality / Case Level (`n={len(manifest):,}`):** Benign (`0`) = `{(manifest['binary_label'] == 0).sum():,}`, Malignant (`1`) = `{(manifest['binary_label'] == 1).sum():,}`",
            f"- **Physical Full-Mammogram Level (`n={len(unique_df):,}`, aggregated via `max(binary_label)`):** Benign (`0`) = `{(unique_df['image_binary_label'] == 0).sum():,}`, Malignant (`1`) = `{(unique_df['image_binary_label'] == 1).sum():,}` (`{int(unique_df['has_mixed_binary_labels'].sum())}` images contain both benign and malignant abnormalities)",
        ]
    )
    write_text_report(REPORTS_DIR / "08_manifest_summary.md", "\n".join(rep) + "\n")
    LOGGER.info(
        "Manifests built: case_rows=%d, unique_images=%d",
        len(manifest),
        len(unique_df),
    )


if __name__ == "__main__":
    main()
