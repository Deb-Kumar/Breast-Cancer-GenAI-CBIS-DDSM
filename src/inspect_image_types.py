
import pandas as pd
from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"
JPEG_DIR = PROJECT_DIR / "data" / "raw" / "jpeg"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

# Select records with missing SeriesDescription
missing = dicom[
    dicom["SeriesDescription"].isna()
].copy()

print("Missing SeriesDescription records:", len(missing))

results = []

for _, row in missing.iterrows():

    relative_path = Path(
        str(row["image_path"]).replace("\\", "/")
    ).relative_to("CBIS-DDSM/jpeg")

    image_path = JPEG_DIR / relative_path

    if not image_path.is_file():
        continue

    try:
        with Image.open(image_path) as img:
            width, height = img.size

        results.append({
            "PatientID": row["PatientID"],
            "image_path": str(image_path),
            "width": width,
            "height": height,
            "pixels": width * height,
            "Rows_metadata": row["Rows"],
            "Columns_metadata": row["Columns"]
        })

    except Exception as e:
        print("Image read error:", image_path, e)

result_df = pd.DataFrame(results)

print("\n========== IMAGE DIMENSION SUMMARY ==========")
print(result_df[["width", "height"]].describe())

print("\n========== FIRST 30 IMAGES ==========")
print(result_df.head(30).to_string(index=False))

print("\n========== PATIENT IMAGE DIMENSIONS ==========")

result_df.to_csv(
    PROJECT_DIR / "missing_description_image_dimensions.csv",
    index=False
)

print("Saved: missing_description_image_dimensions.csv")
