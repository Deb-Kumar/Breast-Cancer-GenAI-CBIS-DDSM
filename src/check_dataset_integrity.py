
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"
JPEG_DIR = PROJECT_DIR / "data" / "raw" / "jpeg"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

# Keep only full mammogram images
full = dicom[
    dicom["SeriesDescription"].astype(str).str.lower()
    == "full mammogram images"
].copy()

print("Full mammogram records:", len(full))

# Convert metadata image paths to actual local paths
full["local_path"] = full["image_path"].apply(
    lambda x: JPEG_DIR / Path(str(x).replace("\\", "/")).relative_to("CBIS-DDSM/jpeg")
)

# Check whether files exist
full["file_exists"] = full["local_path"].apply(
    lambda p: p.is_file()
)

print("JPEG files successfully matched:", full["file_exists"].sum())
print("JPEG files missing:", (~full["file_exists"]).sum())

print("\n========== PATIENT ID MATCHING ==========")

mass = pd.read_csv(
    CSV_DIR / "mass_case_description_train_set.csv"
)

csv_patient_folder = (
    mass["image file path"].dropna().iloc[0].split("/")[0]
)

print("CSV patient folder:", csv_patient_folder)

patient_matches = full[
    full["PatientID"].astype(str) == csv_patient_folder
]

print("Matching full mammogram records:", len(patient_matches))

if not patient_matches.empty:
    print(
        patient_matches[
            ["PatientID", "SeriesDescription", "image_path", "local_path"]
        ].to_string(index=False)
    )
