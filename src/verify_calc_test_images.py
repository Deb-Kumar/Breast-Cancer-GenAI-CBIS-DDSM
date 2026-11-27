
import pandas as pd
from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"
JPEG_DIR = PROJECT_DIR / "data" / "raw" / "jpeg"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")
calc_test = pd.read_csv(
    CSV_DIR / "calc_case_description_test_set.csv"
)

# Extract exact folder UID from CSV DICOM paths
calc_test["folder_uid"] = (
    calc_test["image file path"].astype(str)
    .str.extract(r"([^/\\]+)[/\\][^/\\]+\.dcm$", expand=False)
)

dicom["folder_uid"] = (
    dicom["image_path"].astype(str)
    .str.extract(r"jpeg[/\\]([^/\\]+)[/\\]", expand=False)
)

# Exact UID mapping
merged = calc_test.merge(
    dicom,
    on="folder_uid",
    how="left",
    suffixes=("_csv", "_metadata")
)

results = []

for _, row in merged.iterrows():

    relative_path = str(row["image_path"]).replace(
        "CBIS-DDSM/jpeg/", ""
    ).replace("\\", "/")

    image_path = JPEG_DIR / relative_path

    width = height = None

    if image_path.is_file():
        with Image.open(image_path) as img:
            width, height = img.size

    results.append({
        "patient_id": row["patient_id"],
        "pathology": row["pathology"],
        "SeriesDescription": row["SeriesDescription"],
        "image_path": str(image_path),
        "exists": image_path.is_file(),
        "width": width,
        "height": height
    })

result = pd.DataFrame(results)

print("Total cases:", len(result))
print("Existing JPEGs:", result["exists"].sum())
print("\nImage types:")
print(result["SeriesDescription"].value_counts(dropna=False))

print("\nDimensions of missing-description images:")
print(
    result.loc[
        result["SeriesDescription"].isna(),
        ["width", "height"]
    ].describe()
)

print("\nMissing-description image dimensions:")
print(
    result.loc[
        result["SeriesDescription"].isna(),
        ["width", "height"]
    ].value_counts().head(20)
)

output = PROJECT_DIR / "calc_test_image_verification.csv"
result.to_csv(output, index=False)

print("\nSaved:", output)

