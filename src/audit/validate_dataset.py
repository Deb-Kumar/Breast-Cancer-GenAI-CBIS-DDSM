"""Task 8: Automated End-to-End Dataset Validation Script.

Verifies all 10 mandatory research integrity invariants on the final manifests
and splits, and outputs CSV and Markdown validation reports.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from PIL import Image

from src.preprocessing.create_splits import assign_participant_splits, build_participant_table
from src.utils.config import (
    MANIFESTS_DIR,
    PROCESSED_REPORTS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SPLITS_DIR,
    ensure_output_dirs,
    setup_logger,
)
from src.utils.io import load_all_case_csvs, write_text_report

LOGGER = setup_logger("validate_dataset", "phase8_validate_dataset.log")


@dataclass
class CheckResult:
    """Single validation assertion outcome."""

    check_id: str
    check_name: str
    passed: bool
    observed_value: str
    expected_rule: str


def run_validation() -> tuple[list[CheckResult], pd.DataFrame, pd.DataFrame]:
    """Execute all automated validation checks and return structured results."""
    raw_cases = load_all_case_csvs()
    manifest = pd.read_csv(MANIFESTS_DIR / "cbis_ddsm_manifest.csv")
    unique_manifest = pd.read_csv(MANIFESTS_DIR / "cbis_ddsm_unique_image_manifest.csv")
    splits_cases = pd.read_csv(SPLITS_DIR / "cbis_ddsm_splits_cases.csv")
    splits_unique = pd.read_csv(SPLITS_DIR / "cbis_ddsm_splits_unique_images.csv")

    checks: list[CheckResult] = []

    # 1. Unique case identifiers & raw row count preservation
    unique_case_ids = manifest["case_id"].nunique()
    checks.append(
        CheckResult(
            "CHK_01",
            "Unique case_id & raw CSV row preservation",
            unique_case_ids == len(manifest) == len(raw_cases),
            f"manifest={len(manifest)}, unique_case_id={unique_case_ids}, raw={len(raw_cases)}",
            "manifest == unique_case_id == raw_csv_rows (3,568)",
        )
    )

    # 2. Every accepted image path exists on disk
    unique_paths = sorted(manifest["jpeg_path"].dropna().unique())
    missing_paths = [p for p in unique_paths if not (PROJECT_ROOT / p).is_file()]
    checks.append(
        CheckResult(
            "CHK_02",
            "Every accepted image path exists on disk",
            len(missing_paths) == 0 and int(manifest["jpeg_path"].isna().sum()) == 0,
            f"unique_paths={len(unique_paths)}, missing={len(missing_paths)}",
            "missing == 0 and no null jpeg_path",
        )
    )

    # 3. Every accepted image opens and verifies via Pillow
    decode_failures = 0
    invalid_dims = 0
    for rel_p in unique_paths:
        try:
            with Image.open(PROJECT_ROOT / rel_p) as im:
                im.verify()
            with Image.open(PROJECT_ROOT / rel_p) as im2:
                w, h = im2.size
                if w < 1000 or h < 1000 or im2.mode != "L":
                    invalid_dims += 1
        except Exception:
            decode_failures += 1
    checks.append(
        CheckResult(
            "CHK_03",
            "Every accepted image opens cleanly with Pillow verify()",
            decode_failures == 0,
            f"verified={len(unique_paths) - decode_failures}/{len(unique_paths)}, errors={decode_failures}",
            "decode_failures == 0",
        )
    )

    # 4. Every accepted image has valid full-mammogram dimensions, mode, and non-mask/non-blank pixels
    non_full_flags = int(
        (manifest["is_binary_mask_like"] | manifest["is_blank_or_constant"]).sum()
    )
    checks.append(
        CheckResult(
            "CHK_04",
            "Every accepted image has valid dimensions, L mode, and non-mask/non-blank pixels",
            invalid_dims == 0 and non_full_flags == 0,
            f"invalid_dims={invalid_dims}, binary_or_blank_flags={non_full_flags}",
            "invalid_dims == 0 and binary_or_blank_flags == 0",
        )
    )

    # 5. Valid binary labels
    valid_case_labels = set(manifest["binary_label"].dropna().unique()) <= {0, 1} and (
        manifest["binary_label"].isna().sum() == 0
    )
    valid_unique_labels = set(unique_manifest["image_binary_label"].dropna().unique()) <= {
        0,
        1,
    } and (unique_manifest["image_binary_label"].isna().sum() == 0)
    checks.append(
        CheckResult(
            "CHK_05",
            "Every accepted record has valid binary_label in {0, 1}",
            bool(valid_case_labels and valid_unique_labels),
            f"case_labels={sorted(manifest['binary_label'].unique().tolist())}, null_case={int(manifest['binary_label'].isna().sum())}",
            "binary_label in {0, 1} with 0 nulls",
        )
    )

    # 6. No unresolved image mapping silently accepted
    unresolved_cnt = int((manifest["verified_image_type"] == "UNRESOLVED").sum())
    checks.append(
        CheckResult(
            "CHK_06",
            "No unresolved image mapping silently accepted",
            unresolved_cnt == 0,
            f"unresolved={unresolved_cnt}",
            "unresolved == 0",
        )
    )

    # 7. No participant or patient occurs in multiple splits
    part_sets = {
        sp: set(splits_cases.loc[splits_cases["split"] == sp, "participant_id"])
        for sp in ("train", "val", "test")
    }
    pat_sets = {
        sp: set(splits_cases.loc[splits_cases["split"] == sp, "patient_id"])
        for sp in ("train", "val", "test")
    }
    part_overlaps = (
        len(part_sets["train"] & part_sets["val"])
        + len(part_sets["train"] & part_sets["test"])
        + len(part_sets["val"] & part_sets["test"])
    )
    pat_overlaps = (
        len(pat_sets["train"] & pat_sets["val"])
        + len(pat_sets["train"] & pat_sets["test"])
        + len(pat_sets["val"] & pat_sets["test"])
    )
    checks.append(
        CheckResult(
            "CHK_07",
            "Zero participant_id and patient_id overlap across train/val/test",
            part_overlaps == 0 and pat_overlaps == 0,
            f"participant_overlaps={part_overlaps}, patient_overlaps={pat_overlaps}",
            "overlaps == 0",
        )
    )

    # 8. No duplicate image SHA-256 hash crosses splits
    sha_sets = {
        sp: set(splits_cases.loc[splits_cases["split"] == sp, "jpeg_sha256"])
        for sp in ("train", "val", "test")
    }
    sha_overlaps = (
        len(sha_sets["train"] & sha_sets["val"])
        + len(sha_sets["train"] & sha_sets["test"])
        + len(sha_sets["val"] & sha_sets["test"])
    )
    unique_sha_total = splits_unique["jpeg_sha256"].nunique()
    checks.append(
        CheckResult(
            "CHK_08",
            "Zero duplicate SHA-256 image hashes cross train/val/test splits",
            sha_overlaps == 0 and unique_sha_total == len(splits_unique),
            f"cross_split_sha_overlaps={sha_overlaps}, unique_split_rows={len(splits_unique)}",
            "cross_split_sha_overlaps == 0",
        )
    )

    # 9. Class distributions reported across all splits
    split_dist = (
        splits_cases.groupby(["split", "binary_label"])
        .size()
        .unstack(fill_value=0)
    )
    has_all_classes_in_all_splits = (
        set(split_dist.index) == {"train", "val", "test"}
        and (split_dist > 0).all().all()
    )
    checks.append(
        CheckResult(
            "CHK_09",
            "Class distributions preserved and reported across train/val/test",
            bool(has_all_classes_in_all_splits),
            str(split_dist.to_dict()),
            "All splits non-empty for both classes 0 and 1",
        )
    )

    # 10. Reproducibility check: recomputing participant splits with seed=42 matches saved split CSVs
    part_df = build_participant_table(manifest)
    recomputed_map = assign_participant_splits(part_df, seed=RANDOM_SEED)
    expected_splits = splits_cases["participant_id"].map(recomputed_map)
    reproducible = bool((splits_cases["split"] == expected_splits).all())
    checks.append(
        CheckResult(
            "CHK_10",
            "Deterministic reproducibility of leakage-controlled splits (seed=42)",
            reproducible,
            f"exact_match={reproducible}",
            "exact_match == True",
        )
    )

    return checks, splits_cases, splits_unique


def main() -> None:
    """Run all automated validation checks and emit CSV + Markdown reports."""
    ensure_output_dirs()
    LOGGER.info("Starting Task 8: Automated Dataset Validation")

    checks, splits_cases, splits_unique = run_validation()
    val_df = pd.DataFrame([c.__dict__ for c in checks])

    csv_out = PROCESSED_REPORTS_DIR / "dataset_validation_report.csv"
    val_df.to_csv(csv_out, index=False)

    all_passed = bool(val_df["passed"].all())
    lines = [
        "# Phase 8 — Automated Dataset Validation Report",
        "",
        f"- **Overall Validation Status:** `{'PASSED' if all_passed else 'FAILED'}` (`{int(val_df['passed'].sum())} / {len(val_df)}` checks passed)",
        "",
        "## 1. Automated Verification Matrix",
        "",
        "| Check ID | Validation Rule | Passed | Observed Result | Expected Criterion |",
        "|---|---|---|---|---|",
    ]
    for _, r in val_df.iterrows():
        status_str = "PASS" if r["passed"] else "FAIL"
        lines.append(
            f"| `{r['check_id']}` | {r['check_name']} | **{status_str}** | "
            f"`{r['observed_value']}` | `{r['expected_rule']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Final Verified Split Class Distributions",
            "",
            "| Level | Split | Total | Class 0 (Benign) | Class 1 (Malignant) | Positive Rate |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for sp in ("train", "val", "test"):
        sc = splits_cases[splits_cases["split"] == sp]
        su = splits_unique[splits_unique["split"] == sp]
        lines.append(
            f"| Case-level | `{sp}` | {len(sc):,} | {(sc['binary_label'] == 0).sum():,} | "
            f"{(sc['binary_label'] == 1).sum():,} | {100*(sc['binary_label'] == 1).mean():.2f}% |"
        )
        lines.append(
            f"| Unique-Image | `{sp}` | {len(su):,} | {(su['image_binary_label'] == 0).sum():,} | "
            f"{(su['image_binary_label'] == 1).sum():,} | {100*(su['image_binary_label'] == 1).mean():.2f}% |"
        )

    lines.extend(
        [
            "",
            f"- CSV validation report: `{csv_out.relative_to(PROJECT_ROOT).as_posix()}`",
        ]
    )
    report_md = "\n".join(lines) + "\n"
    write_text_report(REPORTS_DIR / "10_automated_validation_report.md", report_md)
    write_text_report(PROCESSED_REPORTS_DIR / "dataset_validation_report.md", report_md)

    LOGGER.info("Validation finished: overall_passed=%s", all_passed)
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
