
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

# Extract patient IDs from metadata
dicom["patient_id"] = (
    dicom["PatientID"]
    .astype(str)
    .str.extract(r"(P_\d+)", expand=False)
)

# Identify calcification test patients
calc_test = pd.read_csv(
    CSV_DIR / "calc_case_description_test_set.csv"
)

calc_test_ids = set(calc_test["patient_id"].dropna().unique())

# Keep metadata records for these patients
matched = dicom[dicom["patient_id"].isin(calc_test_ids)].copy()

# Group image types by patient
summary = (
    matched.groupby(["patient_id", "SeriesDescription"], dropna=False)
    .size()
    .unstack(fill_value=0)
)

print("========== CALC TEST PATIENT IMAGE TYPES ==========")
print("Total calc test patients:", len(calc_test_ids))
print("Patients found in metadata:", matched["patient_id"].nunique())

print("\nImage type columns:")
print(summary.columns.tolist())

print("\nFirst 30 patients:")
print(summary.head(30).to_string())

# Save results
output = PROJECT_DIR / "calc_test_patient_image_types.csv"
summary.to_csv(output)

print("\nSaved:", output)
