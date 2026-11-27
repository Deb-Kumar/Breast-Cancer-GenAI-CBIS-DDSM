
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")
calc_test = pd.read_csv(
    CSV_DIR / "calc_case_description_test_set.csv"
)

full = dicom[
    dicom["SeriesDescription"].astype(str).str.lower()
    == "full mammogram images"
].copy()

metadata_ids = set(
    full["PatientID"].astype(str).str.extract(
        r"(P_\d+)", expand=False
    ).dropna()
)

calc_test["patient_id"] = calc_test["patient_id"].astype(str)

unmatched = calc_test[
    ~calc_test["patient_id"].isin(metadata_ids)
]

print("Total unmatched records:", len(unmatched))
print("\nUnmatched unique patient IDs:", unmatched["patient_id"].nunique())

print("\n========== FIRST 30 UNMATCHED RECORDS ==========")

columns = [
    "patient_id",
    "left or right breast",
    "image view",
    "abnormality id",
    "pathology",
    "image file path"
]

print(unmatched[columns].head(30).to_string(index=False))

print("\n========== CHECK ALL METADATA SERIES ==========")

all_metadata_ids = set(
    dicom["PatientID"].astype(str).str.extract(
        r"(P_\d+)", expand=False
    ).dropna()
)

unmatched_ids = set(unmatched["patient_id"])

print("Unmatched IDs found in any metadata series:",
      len(unmatched_ids & all_metadata_ids))

print("Unmatched IDs absent from all metadata:",
      len(unmatched_ids - all_metadata_ids))

print("\nFirst 20 IDs absent from all metadata:")
print(sorted(unmatched_ids - all_metadata_ids)[:20])

