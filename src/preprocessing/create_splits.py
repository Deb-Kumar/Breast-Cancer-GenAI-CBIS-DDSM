"""Task 7: Create Leakage-Controlled Participant-Grouped Train / Val / Test Splits.

Groups strictly by `participant_id`, stratifies across participant label and
abnormality modality profile using a fixed random seed (42), and generates
both case-level (n=3,568) and unique physical image-level (n=3,032) split files.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import (
    MANIFESTS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SPLITS_DIR,
    ensure_output_dirs,
    setup_logger,
)
from src.utils.io import write_text_report

LOGGER = setup_logger("create_splits", "phase7_create_splits.log")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def build_participant_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Aggregate manifest to 1 row per participant_id with composite stratification key."""
    rows: list[dict[str, object]] = []
    for part_id, grp in manifest.groupby("participant_id", sort=True):
        ds_types = sorted(grp["dataset_type"].unique())
        scope = "both" if len(ds_types) > 1 else ds_types[0]
        max_lbl = int(grp["binary_label"].max())
        has_mixed = int(grp["binary_label"].nunique() > 1)
        rows.append(
            {
                "participant_id": part_id,
                "max_binary_label": max_lbl,
                "has_mixed_labels": has_mixed,
                "dataset_scope": scope,
                "n_cases": len(grp),
                "n_unique_images": grp["jpeg_sha256"].nunique(),
            }
        )
    part_df = pd.DataFrame(rows).sort_values("participant_id").reset_index(drop=True)
    raw_stratum = (
        part_df["max_binary_label"].astype(str)
        + "_"
        + part_df["has_mixed_labels"].astype(str)
        + "_"
        + part_df["dataset_scope"].astype(str)
    )
    # Collapse any rare strata (< 10 participants) to (max_binary_label, dataset_scope)
    counts = raw_stratum.value_counts()
    fallback = part_df["max_binary_label"].astype(str) + "_" + part_df["dataset_scope"].astype(str)
    part_df["stratify_key"] = raw_stratum.where(raw_stratum.map(counts) >= 10, fallback)
    fb_counts = part_df["stratify_key"].value_counts()
    part_df["stratify_key"] = part_df["stratify_key"].where(
        part_df["stratify_key"].map(fb_counts) >= 10,
        part_df["max_binary_label"].astype(str),
    )
    return part_df


def assign_participant_splits(
    part_df: pd.DataFrame, seed: int = RANDOM_SEED
) -> dict[str, str]:
    """Deterministically assign every participant_id to train / val / test (70/15/15)."""
    train_df, temp_df = train_test_split(
        part_df,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=seed,
        stratify=part_df["stratify_key"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=seed,
        stratify=temp_df["stratify_key"],
    )

    assignment: dict[str, str] = {}
    for pid in train_df["participant_id"]:
        assignment[str(pid)] = "train"
    for pid in val_df["participant_id"]:
        assignment[str(pid)] = "val"
    for pid in test_df["participant_id"]:
        assignment[str(pid)] = "test"
    return assignment


def main() -> None:
    """Create leakage-controlled train, val, and test splits and save split files."""
    ensure_output_dirs()
    LOGGER.info("Starting Task 7: Generating Leakage-Controlled Splits (seed=%d)", RANDOM_SEED)

    manifest = pd.read_csv(MANIFESTS_DIR / "cbis_ddsm_manifest.csv")
    unique_manifest = pd.read_csv(MANIFESTS_DIR / "cbis_ddsm_unique_image_manifest.csv")

    unresolved = manifest[manifest["verified_image_type"] == "UNRESOLVED"]
    if not unresolved.empty:
        raise RuntimeError(
            f"Cannot build splits: {len(unresolved)} unresolved records in manifest."
        )

    part_df = build_participant_table(manifest)
    split_map = assign_participant_splits(part_df, seed=RANDOM_SEED)

    manifest["split"] = manifest["participant_id"].map(split_map)
    unique_manifest["split"] = unique_manifest["participant_id"].map(split_map)

    if manifest["split"].isna().any() or unique_manifest["split"].isna().any():
        raise RuntimeError("Missing split assignment for one or more records.")

    # Verify zero leakage immediately before writing files
    for col in ("participant_id", "patient_id", "jpeg_sha256"):
        sets = {
            sp: set(manifest.loc[manifest["split"] == sp, col])
            for sp in ("train", "val", "test")
        }
        assert sets["train"].isdisjoint(sets["val"]), f"Leakage train-val on {col}"
        assert sets["train"].isdisjoint(sets["test"]), f"Leakage train-test on {col}"
        assert sets["val"].isdisjoint(sets["test"]), f"Leakage val-test on {col}"

    # Write combined and per-split CSVs
    manifest.to_csv(SPLITS_DIR / "cbis_ddsm_splits_cases.csv", index=False)
    unique_manifest.to_csv(SPLITS_DIR / "cbis_ddsm_splits_unique_images.csv", index=False)
    for sp in ("train", "val", "test"):
        manifest[manifest["split"] == sp].to_csv(SPLITS_DIR / f"{sp}_cases.csv", index=False)
        unique_manifest[unique_manifest["split"] == sp].to_csv(
            SPLITS_DIR / f"{sp}_unique_images.csv", index=False
        )

    # Compute summary statistics for Markdown report
    lines = [
        "# Phase 7 — Leakage-Controlled Train / Validation / Test Splits Report",
        "",
        f"- **Grouping Unit:** `participant_id` (derived from `patient_id` + connected UID/SHA-256 verification)",
        f"- **Target Proportions:** `70%` Train / `15%` Validation / `15%` Independent Test",
        f"- **Fixed Random Seed:** `{RANDOM_SEED}`",
        "- **Cross-Split Overlap Checks:**",
        "  - `participant_id` overlap (`train ∩ val`, `train ∩ test`, `val ∩ test`): `0`, `0`, `0`",
        "  - `patient_id` overlap (`train ∩ val`, `train ∩ test`, `val ∩ test`): `0`, `0`, `0`",
        "  - `jpeg_sha256` duplicate image overlap (`train ∩ val`, `train ∩ test`, `val ∩ test`): `0`, `0`, `0`",
        "",
        "## 1. Case-Level Split Distribution (`n=3,568`)",
        "",
        "| Split | Participants | Cases | Benign (`0`) | Malignant (`1`) | Malignant % | Mass Cases | Calc Cases |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in ("train", "val", "test"):
        sub = manifest[manifest["split"] == sp]
        n_part = sub["participant_id"].nunique()
        n_ben = int((sub["binary_label"] == 0).sum())
        n_mal = int((sub["binary_label"] == 1).sum())
        mal_pct = 100.0 * n_mal / len(sub)
        n_mass = int((sub["dataset_type"] == "mass").sum())
        n_calc = int((sub["dataset_type"] == "calcification").sum())
        lines.append(
            f"| `{sp}` | {n_part:,} ({100*n_part/len(part_df):.1f}%) | "
            f"{len(sub):,} ({100*len(sub)/len(manifest):.1f}%) | {n_ben:,} | {n_mal:,} | "
            f"{mal_pct:.2f}% | {n_mass:,} | {n_calc:,} |"
        )

    lines.extend(
        [
            "",
            "## 2. Unique Physical Full-Mammogram Split Distribution (`n=3,032`)",
            "",
            "This deduplicated image-level view guarantees one row per unique JPEG file (`jpeg_sha256`) for full-image E1–E4 classification and generative model training without duplicate image inflation:",
            "",
            "| Split | Participants | Unique Images | Benign (`0`) | Malignant (`1`) | Malignant % | Mixed-Label Images |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sp in ("train", "val", "test"):
        sub = unique_manifest[unique_manifest["split"] == sp]
        n_part = sub["participant_id"].nunique()
        n_ben = int((sub["image_binary_label"] == 0).sum())
        n_mal = int((sub["image_binary_label"] == 1).sum())
        mal_pct = 100.0 * n_mal / len(sub)
        n_mix = int(sub["has_mixed_binary_labels"].sum())
        lines.append(
            f"| `{sp}` | {n_part:,} | {len(sub):,} ({100*len(sub)/len(unique_manifest):.1f}%) | "
            f"{n_ben:,} | {n_mal:,} | {mal_pct:.2f}% | {n_mix} |"
        )

    lines.extend(
        [
            "",
            "## 3. Experimental Protocol Rules for E1–E4",
            "",
            "- **Independent Fixed Test Set:** `data/processed/splits/test_unique_images.csv` (and `test_cases.csv`) MUST remain completely untouched and identical across E1, E2, E3, and E4.",
            "- **Validation Set:** `data/processed/splits/val_unique_images.csv` contains real images only (never synthetic images) for model selection and early stopping.",
            "- **Generative Training Isolation:** GAN (E3) and Diffusion (E4) models MUST be trained strictly on `train_unique_images.csv` (or `train_cases.csv`) without access to `val` or `test`.",
            "",
            "## 4. Split Files Generated",
            "",
            "- `data/processed/splits/cbis_ddsm_splits_cases.csv`",
            "- `data/processed/splits/train_cases.csv`, `val_cases.csv`, `test_cases.csv`",
            "- `data/processed/splits/cbis_ddsm_splits_unique_images.csv`",
            "- `data/processed/splits/train_unique_images.csv`, `val_unique_images.csv`, `test_unique_images.csv`",
        ]
    )

    write_text_report(
        REPORTS_DIR / "09_leakage_controlled_splits_report.md",
        "\n".join(lines) + "\n",
    )
    LOGGER.info("Leakage-controlled splits created successfully.")


if __name__ == "__main__":
    main()
