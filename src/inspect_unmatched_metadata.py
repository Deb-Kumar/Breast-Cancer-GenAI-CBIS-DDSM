
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"

# Load files
dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")
calc_test = pd.read_csv(
    CSV_DIR / "calc_case_description_test_set.csv"
)

# Extract patient IDs from metadata
dicom["extracted_patient_id"] = (
    dicom["PatientID"]
    .astype(str)
    .str.extract(r"(P_\d+)", expand=False)
)

# Identify patients missing from full mammogram metadata
full_ids = set(
    dicom.loc[
        dicom["SeriesDescription"].astype(str).str.lower()
        == "full mammogram images",
        "extracted_patient_id"
    ].dropna()
)

calc_ids = set(calc_test["patient_id"].astype(str))
unmatched_ids = sorted(calc_ids - full_ids)

print("Unmatched patient IDs:", len(unmatched_ids))

# Inspect all metadata records for those patients
unmatched_metadata = dicom[
    dicom["extracted_patient_id"].isin(unmatched_ids)
].copy()

print("\n========== SERIES DISTRIBUTION ==========")
print(
    unmatched_metadata["SeriesDescription"]
    .fillna("MISSING")
    .value_counts()
    .to_string()
)

print("\n========== RECORDS PER PATIENT ==========")
print(
    unmatched_metadata.groupby(
        ["extracted_patient_id", "SeriesDescription"],
        dropna=False
    ).size().head(40).to_string()
)

print("\n========== SAMPLE METADATA RECORDS ==========")
columns = [
    "PatientID",
    "SeriesDescription",
    "file_path",
    "image_path"
]

print(
    unmatched_metadata[columns]
    .head(25)
    .to_string(index=False)
)

print("\n========== CHECK CSV PATIENT ID FORMAT ==========")
print(
    calc_test.loc[
        calc_test["patient_id"].isin(unmatched_ids),
        ["patient_id", "image file path"]
    ].head(10).to_string(index=False)
)

