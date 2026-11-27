"""Project paths, constants, and logging configuration."""

from __future__ import annotations

import logging
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
RAW_CSV_DIR: Path = RAW_DIR / "csv"
RAW_JPEG_DIR: Path = RAW_DIR / "jpeg"

PROCESSED_DIR: Path = DATA_DIR / "processed"
MANIFESTS_DIR: Path = PROCESSED_DIR / "manifests"
SPLITS_DIR: Path = PROCESSED_DIR / "splits"
PROCESSED_REPORTS_DIR: Path = PROCESSED_DIR / "reports"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
CONTACT_SHEETS_DIR: Path = REPORTS_DIR / "contact_sheets"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

CASE_DATASETS: tuple[dict[str, str], ...] = (
    {
        "filename": "mass_case_description_train_set.csv",
        "dataset_type": "mass",
        "original_split": "train",
        "dataset_key": "mass_train",
    },
    {
        "filename": "mass_case_description_test_set.csv",
        "dataset_type": "mass",
        "original_split": "test",
        "dataset_key": "mass_test",
    },
    {
        "filename": "calc_case_description_train_set.csv",
        "dataset_type": "calcification",
        "original_split": "train",
        "dataset_key": "calc_train",
    },
    {
        "filename": "calc_case_description_test_set.csv",
        "dataset_type": "calcification",
        "original_split": "test",
        "dataset_key": "calc_test",
    },
)

DICOM_INFO_FILE: Path = RAW_CSV_DIR / "dicom_info.csv"
META_FILE: Path = RAW_CSV_DIR / "meta.csv"

PATHOLOGY_TO_BINARY: dict[str, int] = {
    "MALIGNANT": 1,
    "BENIGN": 0,
    "BENIGN_WITHOUT_CALLBACK": 0,
}

RANDOM_SEED: int = 42


def ensure_output_dirs() -> None:
    """Create standard output directories without altering raw data."""
    for directory in (
        MANIFESTS_DIR,
        SPLITS_DIR,
        PROCESSED_REPORTS_DIR,
        REPORTS_DIR,
        CONTACT_SHEETS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str, log_filename: str) -> logging.Logger:
    """Configure a deterministic console + file logger under logs/."""
    ensure_output_dirs()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        file_handler = logging.FileHandler(LOGS_DIR / log_filename, encoding="utf-8")
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger
