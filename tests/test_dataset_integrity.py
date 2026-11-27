"""Automated pytest suite for CBIS-DDSM path normalization, manifests, and leakage-controlled splits."""

from __future__ import annotations

import pandas as pd

from src.preprocessing.create_splits import assign_participant_splits, build_participant_table
from src.utils.config import (
    MANIFESTS_DIR,
    PATHOLOGY_TO_BINARY,
    PROJECT_ROOT,
    RANDOM_SEED,
    SPLITS_DIR,
)
from src.utils.path_utils import (
    extract_patient_id,
    normalize_laterality,
    normalize_view,
    parse_case_dicom_path,
    parse_metadata_path,
)


def test_parse_case_dicom_path_strips_embedded_newline() -> None:
    raw = (
        "Calc-Test_P_00038_LEFT_CC_1/1.3.6.1.4.1.9590.100.1.2.161/"
        "1.3.6.1.4.1.9590.100.1.2.419/000001.dcm\n"
    )
    parsed = parse_case_dicom_path(raw)
    assert parsed.parse_ok is True
    assert parsed.has_trailing_or_internal_newline is True
    assert parsed.case_folder == "Calc-Test_P_00038_LEFT_CC_1"
    assert parsed.study_uid == "1.3.6.1.4.1.9590.100.1.2.161"
    assert parsed.series_uid == "1.3.6.1.4.1.9590.100.1.2.419"
    assert parsed.dicom_filename == "000001.dcm"


def test_parse_metadata_path_windows_and_posix() -> None:
    win = r"CBIS-DDSM\jpeg\1.3.6.1.4.1.9590.100.1.2.999\1-043.jpg"
    parsed = parse_metadata_path(win, "CBIS-DDSM/jpeg")
    assert parsed.parse_ok is True
    assert parsed.series_uid == "1.3.6.1.4.1.9590.100.1.2.999"
    assert parsed.filename == "1-043.jpg"


def test_identifier_and_label_normalizers() -> None:
    assert extract_patient_id("Calc-Training_P_00232_RIGHT_CC") == "P_00232"
    assert extract_patient_id("P_00562_LEFT_CC_2.dcm") == "P_00562"
    assert normalize_laterality("Left Breast") == "LEFT"
    assert normalize_laterality("R") == "RIGHT"
    assert normalize_view(" mlo ") == "MLO"
    assert PATHOLOGY_TO_BINARY == {
        "MALIGNANT": 1,
        "BENIGN": 0,
        "BENIGN_WITHOUT_CALLBACK": 0,
    }


def test_manifests_are_complete_and_resolved() -> None:
    manifest = pd.read_csv(MANIFESTS_DIR / "cbis_ddsm_manifest.csv")
    unique_manifest = pd.read_csv(MANIFESTS_DIR / "cbis_ddsm_unique_image_manifest.csv")

    assert len(manifest) == 3568
    assert manifest["case_id"].nunique() == 3568
    assert (manifest["verified_image_type"] == "full_mammogram").all()
    assert manifest["jpeg_exists"].all()
    assert manifest["jpeg_readable"].all()
    assert (~manifest["is_binary_mask_like"]).all()
    assert (~manifest["is_blank_or_constant"]).all()
    assert set(manifest["binary_label"].unique()) == {0, 1}

    assert len(unique_manifest) == 3032
    assert unique_manifest["jpeg_sha256"].nunique() == 3032
    assert set(unique_manifest["image_binary_label"].unique()) == {0, 1}


def test_splits_have_zero_leakage_and_are_reproducible() -> None:
    manifest = pd.read_csv(MANIFESTS_DIR / "cbis_ddsm_manifest.csv")
    splits_cases = pd.read_csv(SPLITS_DIR / "cbis_ddsm_splits_cases.csv")
    splits_unique = pd.read_csv(SPLITS_DIR / "cbis_ddsm_splits_unique_images.csv")

    assert len(splits_cases) == 3568
    assert len(splits_unique) == 3032
    assert set(splits_cases["split"].unique()) == {"train", "val", "test"}

    for col in ("participant_id", "patient_id", "jpeg_sha256"):
        tr = set(splits_cases.loc[splits_cases["split"] == "train", col])
        va = set(splits_cases.loc[splits_cases["split"] == "val", col])
        te = set(splits_cases.loc[splits_cases["split"] == "test", col])
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)

    # Check individual split CSV files match master split CSV
    for sp in ("train", "val", "test"):
        sp_cases = pd.read_csv(SPLITS_DIR / f"{sp}_cases.csv")
        sp_unique = pd.read_csv(SPLITS_DIR / f"{sp}_unique_images.csv")
        assert len(sp_cases) == int((splits_cases["split"] == sp).sum())
        assert len(sp_unique) == int((splits_unique["split"] == sp).sum())
        assert all((PROJECT_ROOT / p).is_file() for p in sp_unique["jpeg_path"].head(20))

    # Reproducibility check
    part_df = build_participant_table(manifest)
    recomputed = assign_participant_splits(part_df, seed=RANDOM_SEED)
    assert (splits_cases["split"] == splits_cases["participant_id"].map(recomputed)).all()
