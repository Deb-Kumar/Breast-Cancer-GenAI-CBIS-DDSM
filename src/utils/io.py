"""Dataset loading and deterministic report writing utilities."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.utils.config import (
    CASE_DATASETS,
    DICOM_INFO_FILE,
    META_FILE,
    RAW_CSV_DIR,
    ensure_output_dirs,
)
from src.utils.path_utils import (
    extract_patient_id,
    normalize_laterality,
    normalize_view,
    parse_case_dicom_path,
    parse_metadata_path,
)


def load_all_case_csvs(csv_dir: Path = RAW_CSV_DIR) -> pd.DataFrame:
    """Load all four CBIS-DDSM case CSVs without mutating raw files.

    Normalizes only derived helper columns while retaining original pathology,
    raw path strings, and split provenance.
    """
    frames: list[pd.DataFrame] = []
    for meta in CASE_DATASETS:
        path = csv_dir / meta["filename"]
        df = pd.read_csv(path)
        df = df.copy()
        df["source_csv"] = meta["filename"]
        df["dataset_type"] = meta["dataset_type"]
        df["original_split"] = meta["original_split"]
        df["dataset_key"] = meta["dataset_key"]
        df["source_row_index"] = df.index.astype(int)

        # Harmonize breast_density vs breast density into canonical column without dropping source
        if "breast_density" in df.columns:
            df["breast_density_canonical"] = df["breast_density"]
        elif "breast density" in df.columns:
            df["breast_density_canonical"] = df["breast density"]
        else:
            df["breast_density_canonical"] = pd.NA

        df["case_id"] = (
            df["dataset_key"].astype(str)
            + "__"
            + df["source_row_index"].astype(str).str.zfill(4)
            + "__"
            + df["patient_id"].astype(str).str.strip()
            + "_"
            + df["left or right breast"].astype(str).str.strip()
            + "_"
            + df["image view"].astype(str).str.strip()
            + "_abn"
            + df["abnormality id"].astype(str).str.strip()
        )

        for col, prefix in (
            ("image file path", "img"),
            ("cropped image file path", "crop"),
            ("ROI mask file path", "roi"),
        ):
            parsed = df[col].apply(parse_case_dicom_path)
            df[f"{prefix}_raw_path"] = parsed.apply(lambda p: p.raw_path)
            df[f"{prefix}_cleaned_path"] = parsed.apply(lambda p: p.cleaned_path)
            df[f"{prefix}_has_newline"] = parsed.apply(
                lambda p: p.has_trailing_or_internal_newline
            )
            df[f"{prefix}_case_folder"] = parsed.apply(lambda p: p.case_folder)
            df[f"{prefix}_study_uid"] = parsed.apply(lambda p: p.study_uid)
            df[f"{prefix}_series_uid"] = parsed.apply(lambda p: p.series_uid)
            df[f"{prefix}_dcm_filename"] = parsed.apply(lambda p: p.dicom_filename)

        df["laterality_norm"] = df["left or right breast"].apply(normalize_laterality)
        df["view_norm"] = df["image view"].apply(normalize_view)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined


def load_dicom_info(path: Path = DICOM_INFO_FILE) -> pd.DataFrame:
    """Load dicom_info.csv with parsed path/UID/patient/laterality helper fields."""
    df = pd.read_csv(path)
    df = df.copy()
    parsed_dcm = df["file_path"].apply(lambda x: parse_metadata_path(x, "CBIS-DDSM/dicom"))
    parsed_img = df["image_path"].apply(lambda x: parse_metadata_path(x, "CBIS-DDSM/jpeg"))

    df["dcm_series_uid"] = parsed_dcm.apply(lambda p: p.series_uid)
    df["dcm_filename"] = parsed_dcm.apply(lambda p: p.filename)
    df["jpeg_series_uid"] = parsed_img.apply(lambda p: p.series_uid)
    df["jpeg_filename"] = parsed_img.apply(lambda p: p.filename)
    df["patient_id_extracted"] = df["PatientID"].apply(extract_patient_id)
    df["laterality_from_tag"] = df["Laterality"].apply(normalize_laterality)
    df["laterality_from_body"] = df["BodyPartExamined"].apply(normalize_laterality)
    df["laterality_effective"] = df["laterality_from_tag"].fillna(df["laterality_from_body"])
    df["view_effective"] = df["PatientOrientation"].apply(normalize_view)
    df["series_desc_clean"] = df["SeriesDescription"].where(df["SeriesDescription"].notna(), None)

    folder_counts = df.groupby("SeriesInstanceUID")["SOPInstanceUID"].transform("count")
    df["series_folder_image_count"] = folder_counts
    return df


def load_meta_csv(path: Path = META_FILE) -> pd.DataFrame:
    """Load meta.csv containing series-level CBIS-DDSM descriptions."""
    return pd.read_csv(path).copy()


def write_text_report(path: Path, content: str) -> None:
    """Write a UTF-8 Markdown or text report cleanly."""
    ensure_output_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
