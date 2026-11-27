
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"
JPEG_DIR = PROJECT_DIR / "data" / "raw" / "jpeg"

# Load metadata
dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

# Keep full mammograms only
full = dicom[
    dicom["SeriesDescription"].astype(str).str.lower()
    == "full mammogram images"
].copy()

# Create PatientID -> JPEG path mapping
full["patient_id"] = (
    full["PatientID"]
    .astype(str)
    .str.extract(r"(P_\d+)", expand=False)
)

full["local_path"] = full["image_path"].apply(
    lambda x: JPEG_DIR / Path(
        str(x).replace("\\", "/")
    ).relative_to("CBIS-DDSM/jpeg")
)

# Group all full mammograms by patient
patient_images = (
    full.groupby("patient_id")["local_path"]
    .apply(list)
    .to_dict()
)

files = [
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv",
]

print("========== CSV TO FULL MAMMOGRAM MAPPING ==========")

for filename in files:
    df = pd.read_csv(CSV_DIR / filename)

    matched = 0
    missing = 0

    for _, row in df.iterrows():
        patient_id = str(row["patient_id"])
        images = patient_images.get(patient_id, [])

        if images and all(p.is_file() for p in images):
            matched += 1
        else:
            missing += 1

    print(f"\n{filename}")
    print("CSV records:", len(df))
    print("Records with patient mammograms:", matched)
    print("Records without patient mammograms:", missing)

print("\n========== DUPLICATE IMAGE CHECK ==========")
print("Full mammogram image paths:", full["image_path"].nunique())
print("Total full mammogram records:", len(full))
