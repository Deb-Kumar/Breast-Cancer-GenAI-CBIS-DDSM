"""Path normalization and DICOM/JPEG UID parsing helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

UID_SEGMENT_PATTERN = re.compile(r"^1\.3\.6\.1\.4\.1\.9590\.100\.1\.2\.\d+$")
PATIENT_ID_PATTERN = re.compile(r"(P_\d+)")


@dataclass(frozen=True)
class ParsedCaseDicomPath:
    """Structured components extracted from a case-description DICOM path."""

    raw_path: str
    cleaned_path: str
    has_trailing_or_internal_newline: bool
    case_folder: str | None
    study_uid: str | None
    series_uid: str | None
    dicom_filename: str | None
    parse_ok: bool


@dataclass(frozen=True)
class ParsedMetadataPath:
    """Structured components extracted from dicom_info.csv file_path / image_path."""

    raw_path: str
    normalized_path: str
    prefix: str | None
    series_uid: str | None
    filename: str | None
    parse_ok: bool


def clean_raw_path(value: object) -> tuple[str, bool]:
    """Normalize slashes and strip surrounding whitespace/newlines."""
    raw = "" if value is None else str(value)
    has_newline = ("\n" in raw) or ("\r" in raw)
    cleaned = raw.strip().replace("\\", "/")
    return cleaned, has_newline


def parse_case_dicom_path(value: object) -> ParsedCaseDicomPath:
    """Parse `<CaseFolder>/<StudyUID>/<SeriesUID>/<Filename>.dcm` from case CSVs."""
    raw = "" if value is None else str(value)
    cleaned, has_nl = clean_raw_path(value)
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) == 4 and parts[3].lower().endswith(".dcm"):
        return ParsedCaseDicomPath(
            raw_path=raw,
            cleaned_path=cleaned,
            has_trailing_or_internal_newline=has_nl,
            case_folder=parts[0],
            study_uid=parts[1],
            series_uid=parts[2],
            dicom_filename=parts[3],
            parse_ok=True,
        )
    return ParsedCaseDicomPath(
        raw_path=raw,
        cleaned_path=cleaned,
        has_trailing_or_internal_newline=has_nl,
        case_folder=parts[0] if len(parts) > 0 else None,
        study_uid=parts[1] if len(parts) > 1 else None,
        series_uid=parts[-2] if len(parts) >= 2 else None,
        dicom_filename=parts[-1] if len(parts) >= 1 else None,
        parse_ok=False,
    )


def parse_metadata_path(value: object, expected_root: str) -> ParsedMetadataPath:
    """Parse `CBIS-DDSM/<dicom|jpeg>/<SeriesUID>/<filename>` from dicom_info.csv."""
    raw = "" if value is None else str(value)
    cleaned, _ = clean_raw_path(value)
    prefix_token = f"{expected_root.strip('/')}/"
    idx = cleaned.lower().find(prefix_token.lower())
    if idx != -1:
        sub = cleaned[idx + len(prefix_token) :]
        parts = [p for p in sub.split("/") if p]
        if len(parts) == 2:
            return ParsedMetadataPath(
                raw_path=raw,
                normalized_path=cleaned,
                prefix=cleaned[: idx + len(prefix_token) - 1],
                series_uid=parts[0],
                filename=parts[1],
                parse_ok=True,
            )
    parts = [p for p in cleaned.split("/") if p]
    return ParsedMetadataPath(
        raw_path=raw,
        normalized_path=cleaned,
        prefix=None,
        series_uid=parts[-2] if len(parts) >= 2 else None,
        filename=parts[-1] if len(parts) >= 1 else None,
        parse_ok=False,
    )


def resolve_local_jpeg_path(image_path_value: object, jpeg_root: Path) -> Path | None:
    """Convert dicom_info `image_path` into a local filesystem path under raw/jpeg."""
    parsed = parse_metadata_path(image_path_value, "CBIS-DDSM/jpeg")
    if not parsed.parse_ok or not parsed.series_uid or not parsed.filename:
        return None
    return jpeg_root / parsed.series_uid / parsed.filename


def extract_patient_id(value: object) -> str | None:
    """Extract canonical `P_<digits>` identifier from a string."""
    if value is None:
        return None
    match = PATIENT_ID_PATTERN.search(str(value))
    return match.group(1) if match else None


def normalize_laterality(value: object) -> str | None:
    """Normalize laterality/body-part strings to `LEFT`, `RIGHT`, or None."""
    if value is None:
        return None
    s = str(value).strip().upper()
    if s in {"L", "LEFT", "LEFT BREAST"}:
        return "LEFT"
    if s in {"R", "RIGHT", "RIGHT BREAST"}:
        return "RIGHT"
    return None


def normalize_view(value: object) -> str | None:
    """Normalize mammography view labels (`CC`, `MLO`, etc.)."""
    if value is None:
        return None
    s = str(value).strip().upper()
    return s if s and s != "NAN" else None
