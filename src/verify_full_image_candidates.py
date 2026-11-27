
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"

df = pd.read_csv(CSV_DIR / "dicom_info.csv")

df["patient_id"] = (
    df["PatientID"].astype(str)
    .str.extract(r"(P_\d+)", expand=False)
)

# Keep records with missing SeriesDescription
missing = df[df["SeriesDescription"].isna()].copy()

# Keep explicitly labelled cropped images
cropped = df[
    df["SeriesDescription"].eq("cropped images")
].copy()

# Compare images using their shared DICOM folder identifier
missing["folder_id"] = (
    missing["image_path"].astype(str)
    .str.extract(r"jpeg/([^/]+)/", expand=False)
)

cropped["folder_id"] = (
    cropped["image_path"].astype(str)
    .str.extract(r"jpeg/([^/]+)/", expand=False)
)

paired = missing.merge(
    cropped[["folder_id", "patient_id", "image_path"]],
    on="folder_id",
    how="inner",
    suffixes=("_candidate", "_cropped")
)

print("Missing-description images:", len(missing))
print("Cropped images:", len(cropped))
print("Matched candidate/cropped pairs:", len(paired))
print("Unique candidate patients:", paired["patient_id_candidate"].nunique())

print("\n========== SAMPLE PAIRED RECORDS ==========")

columns = [
    "patient_id_candidate",
    "image_path_candidate",
    "image_path_cropped"
]

print(paired[columns].head(20).to_string(index=False))

output = PROJECT_DIR / "full_image_candidate_pairs.csv"
paired.to_csv(output, index=False)

print("\nSaved:", output)
