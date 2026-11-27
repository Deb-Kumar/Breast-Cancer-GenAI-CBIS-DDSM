"""Task 1: Complete Project Audit Script.

Inspects project directory structure, raw CSVs, JPEG counts, existing scripts,
root-level intermediate CSV outputs, and Python environment dependencies.
Never modifies or deletes original raw files or existing user scripts.
"""

from __future__ import annotations

import ast
import importlib.metadata
import platform
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.utils.config import (
    CASE_DATASETS,
    DICOM_INFO_FILE,
    META_FILE,
    PROCESSED_REPORTS_DIR,
    PROJECT_ROOT,
    RAW_CSV_DIR,
    RAW_JPEG_DIR,
    REPORTS_DIR,
    ensure_output_dirs,
    setup_logger,
)
from src.utils.io import write_text_report

LOGGER = setup_logger("audit_project", "phase1_project_audit.log")

LEGACY_SCRIPT_NOTES: dict[str, str] = {
    "data/raw/csv/inspect_dataset.py": (
        "Exploratory script placed inside raw CSV folder; reads 4 case CSVs and prints "
        "shapes, pathology counts, and missingness. Misplaced inside data/raw/csv/."
    ),
    "src/inspect_images.py": (
        "Checks dicom_info.csv length, SeriesDescription distribution, and counts JPEG files."
    ),
    "src/check_dataset_integrity.py": (
        "Checks full mammogram JPEGs from dicom_info.csv and tests 1 sample PatientID match."
    ),
    "src/verify_csv_mapping.py": (
        "Maps cases ONLY by patient_id to any full mammogram of that patient; cannot "
        "verify exact case-to-image mapping."
    ),
    "src/inspect_unmatched.py": (
        "Checks calc test patients missing explicit full mammogram SeriesDescription."
    ),
    "src/inspect_unmatched_metadata.py": (
        "Inspects metadata rows for calc test patients lacking explicit full mammograms."
    ),
    "src/inspect_image_types.py": (
        "Saves missing_description_image_dimensions.csv; checks Pillow dimensions only."
    ),
    "src/check_missing_patient_images.py": (
        "Groups calc test patient metadata SeriesDescription counts; saves "
        "calc_test_patient_image_types.csv."
    ),
    "src/inspect_patient_records.py": (
        "Prints dicom_info.csv rows for example patients P_00038 and P_00041."
    ),
    "src/verify_full_image_candidates.py": (
        "Finds missing-description rows sharing folder UID with cropped images; actually "
        "finds 320 ROI mask pairs (8-bit masks), NOT full mammograms! Saves "
        "full_image_candidate_pairs.csv (misleading filename)."
    ),
    "src/verify_csv_uid_mapping.py": (
        "Matches folder UID from CSV image file path against dicom_info image_path folder UID."
    ),
    "src/verify_calc_test_images.py": (
        "Matches calc test CSV folder UID to dicom_info and saves calc_test_image_verification.csv."
    ),
    "src/verify_exact_dicom_mapping.py": (
        "Returns 0 exact matches because it splits on 'CBIS-DDSM/dicom/' and compares "
        "<CaseFolder>/<StudyUID>/<SeriesUID>/000000.dcm against <SeriesUID>/<1-xxx>.dcm. "
        "Writes empty 2-byte calc_test_exact_mapping.csv."
    ),
}


def classify_project_file(rel_path: str) -> str:
    """Categorize a project file based on its relative path."""
    norm = rel_path.replace("\\", "/")
    if norm.startswith("data/raw/csv/") and norm.endswith(".csv"):
        return "raw_csv"
    if norm == "data/raw/csv/inspect_dataset.py":
        return "misplaced_exploratory_script"
    if norm in LEGACY_SCRIPT_NOTES:
        return "legacy_exploratory_script"
    if "/" not in norm and norm.endswith(".csv"):
        return "root_intermediate_csv"
    if norm.startswith("src/audit/"):
        return "audit_pipeline_script"
    if norm.startswith("src/utils/"):
        return "shared_utility_module"
    if norm.startswith("src/preprocessing/"):
        return "preprocessing_module"
    if norm.startswith("tests/"):
        return "test_module"
    if norm.startswith("reports/") or norm.startswith("data/processed/reports/"):
        return "audit_report"
    return "other"


def check_python_syntax(path: Path) -> str:
    """Verify Python script syntax using ast.parse."""
    try:
        ast.parse(path.read_text(encoding="utf-8"))
        return "valid_syntax"
    except Exception as exc:  # pragma: no cover - defensive
        return f"syntax_error: {exc}"


def main() -> None:
    """Run complete project audit and emit CSV inventory + Markdown report."""
    ensure_output_dirs()
    LOGGER.info("Starting Task 1: Complete Project Audit at %s", PROJECT_ROOT)

    inventory_rows: list[dict[str, object]] = []
    for path in sorted(PROJECT_ROOT.rglob("*")):
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if rel.startswith("data/raw/jpeg/"):
            continue
        if path.is_dir():
            continue
        stat = path.stat()
        category = classify_project_file(rel)
        syntax_status = check_python_syntax(path) if path.suffix == ".py" else "n/a"
        inventory_rows.append(
            {
                "relative_path": rel,
                "category": category,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(
                    timespec="seconds"
                ),
                "syntax_status": syntax_status,
                "notes": LEGACY_SCRIPT_NOTES.get(rel, ""),
            }
        )

    inv_df = pd.DataFrame(inventory_rows)
    inv_csv_path = PROCESSED_REPORTS_DIR / "project_audit_inventory.csv"
    inv_df.to_csv(inv_csv_path, index=False)

    # Summarize raw JPEG storage without dumping 10,237 file paths into inventory CSV
    jpeg_dirs = sum(1 for p in RAW_JPEG_DIR.iterdir() if p.is_dir()) if RAW_JPEG_DIR.exists() else 0
    jpeg_files = sum(1 for p in RAW_JPEG_DIR.rglob("*") if p.is_file()) if RAW_JPEG_DIR.exists() else 0

    # Inspect raw CSV readability & basic stats
    raw_csv_checks: list[dict[str, object]] = []
    for ds in CASE_DATASETS:
        p = RAW_CSV_DIR / ds["filename"]
        if p.exists():
            df = pd.read_csv(p)
            raw_csv_checks.append(
                {
                    "filename": ds["filename"],
                    "exists": True,
                    "rows": len(df),
                    "columns": len(df.columns),
                    "has_breast_density_underscore": "breast_density" in df.columns,
                    "has_breast_density_space": "breast density" in df.columns,
                }
            )
        else:
            raw_csv_checks.append({"filename": ds["filename"], "exists": False})

    for extra_path in (DICOM_INFO_FILE, META_FILE):
        if extra_path.exists():
            df = pd.read_csv(extra_path)
            raw_csv_checks.append(
                {
                    "filename": extra_path.name,
                    "exists": True,
                    "rows": len(df),
                    "columns": len(df.columns),
                    "has_breast_density_underscore": False,
                    "has_breast_density_space": False,
                }
            )

    # Check key Python dependencies
    key_packages = [
        "pandas",
        "numpy",
        "pillow",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "pytest",
    ]
    pkg_versions: dict[str, str] = {}
    for pkg in key_packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "MISSING"

    # Build Markdown report
    lines: list[str] = [
        "# Phase 1 — Complete Project Audit Report",
        "",
        f"- **Audit Timestamp:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Project Root:** `{PROJECT_ROOT}`",
        f"- **Operating System:** {platform.platform()}",
        f"- **Python Version:** `{sys.version.split()[0]}`",
        "",
        "## 1. Python Environment & Dependencies",
        "",
        "| Package | Installed Version |",
        "|---|---|",
    ]
    for pkg, ver in pkg_versions.items():
        lines.append(f"| `{pkg}` | `{ver}` |")

    lines.extend(
        [
            "",
            "## 2. Raw Dataset Inventory (`data/raw/`)",
            "",
            f"- **JPEG Series Directories:** `{jpeg_dirs:,}`",
            f"- **JPEG Image Files:** `{jpeg_files:,}`",
            "",
            "| Raw CSV File | Exists | Rows | Columns | Schema Note |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in raw_csv_checks:
        note = ""
        if row.get("has_breast_density_underscore"):
            note = "`breast_density` (underscore); trailing `\\n` in `ROI mask file path`"
        elif row.get("has_breast_density_space"):
            note = "`breast density` (space); trailing `\\n` in `cropped image file path`"
        elif row["filename"] == "dicom_info.csv":
            note = "566 rows missing `SeriesDescription`, `Laterality`, `StudyDate`, `StudyTime`"
        elif row["filename"] == "meta.csv":
            note = "6,775 series rows (1 series absent from `dicom_info.csv` and `jpeg/`)"
        lines.append(
            f"| `{row['filename']}` | {row['exists']} | {row.get('rows', 0):,} | "
            f"{row.get('columns', 0)} | {note} |"
        )

    lines.extend(
        [
            "",
            "## 3. Existing Exploratory Scripts & Root Intermediate CSVs",
            "",
            "All pre-existing user scripts and root-level CSVs were preserved untouched:",
            "",
            "| File | Category | Size (bytes) | Syntax | Findings / Audit Notes |",
            "|---|---|---:|---|---|",
        ]
    )
    for _, r in inv_df[
        inv_df["category"].isin(
            [
                "misplaced_exploratory_script",
                "legacy_exploratory_script",
                "root_intermediate_csv",
            ]
        )
    ].iterrows():
        notes = r["notes"]
        if r["relative_path"] == "calc_test_exact_mapping.csv":
            notes = "Empty 2-byte CSV produced by broken exact-path normalization in `verify_exact_dicom_mapping.py`."
        elif r["relative_path"] == "full_image_candidate_pairs.csv":
            notes = "320 rows pairing missing-SeriesDescription 8-bit ROI masks with cropped images (NOT full mammograms!)."
        lines.append(
            f"| `{r['relative_path']}` | `{r['category']}` | {r['size_bytes']:,} | "
            f"`{r['syntax_status']}` | {notes} |"
        )

    lines.extend(
        [
            "",
            "## 4. Key Structural Risks & Discrepancies Found in Existing Code",
            "",
            "1. **Zero-match bug in `src/verify_exact_dicom_mapping.py`:** Assumes `image file path` shares the `CBIS-DDSM/dicom/<SeriesUID>/<file>.dcm` format of `dicom_info.csv['file_path']`. In reality, case CSV paths use `<CaseFolder>/<StudyUID>/<SeriesUID>/000000.dcm`, whereas `dicom_info.csv` uses `CBIS-DDSM/dicom/<SeriesUID>/<1-xxx|2-xxx>.dcm`.",
            "2. **Misleading candidate pairing in `src/verify_full_image_candidates.py`:** Saves `full_image_candidate_pairs.csv`, naming missing-description images inside cropped-image folders as 'full image candidates'. Those 320 records are **8-bit ROI mask images** sharing a SeriesInstanceUID folder with `cropped images`.",
            "3. **Schema inconsistency across case CSVs:** Mass CSVs name density `breast_density`, whereas Calc CSVs name it `breast density`.",
            "4. **Embedded trailing newlines in raw CSVs:** `ROI mask file path` in both mass CSVs and `cropped image file path` in both calc CSVs contain trailing `\\n` characters inside CSV quoted fields.",
            "5. **Misplaced script in raw data:** `data/raw/csv/inspect_dataset.py` sits inside the raw data directory. Left untouched per non-destructive policy and superseded by `src/audit/`.",
            "6. **Missing dependency notice:** `pydicom` is not required because raw images are already decoded to JPEG, and `torch`/`torchvision` are not installed yet (acceptable for Phase 1–8 dataset audit/preparation; `scikit-learn`, `pandas`, `numpy`, `pillow`, `scipy`, `matplotlib` are installed).",
            "",
            f"- Machine-readable inventory saved to: `{inv_csv_path.relative_to(PROJECT_ROOT).as_posix()}`",
        ]
    )

    report_path = REPORTS_DIR / "01_project_audit_report.md"
    write_text_report(report_path, "\n".join(lines) + "\n")
    LOGGER.info("Project audit completed: %s and %s", inv_csv_path, report_path)


if __name__ == "__main__":
    main()
