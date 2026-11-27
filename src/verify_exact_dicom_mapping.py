
import pandas as pd
from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"
JPEG_DIR = PROJECT_DIR / "data" / "raw" / "jpeg"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

csv_files = [
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv"
]

def normalize_dicom_path(path):
    return str(path).replace("\\", "/").split("CBIS-DDSM/dicom/")[-1].lower()

# Build exact DICOM path lookup
dicom["exact_key"] = dicom["file_path"].apply(normalize_dicom_path)

for filename in csv_files:

    cases = pd.read_csv(CSV_DIR / filename)
    cases["exact_key"] = cases["image file path"].apply(
        normalize_dicom_path
    )

    merged = cases.merge(
        dicom,
        on="exact_key",
        how="left",
        suffixes=("_csv", "_metadata"),
        indicator=True
    )

    print("\n" + "=" * 75)
    print(filename)
    print("=" * 75)

    print("CSV records:", len(cases))
    print("Exact DICOM matches:", (merged["_merge"] == "both").sum())
    print("Unmatched:", (merged["_merge"] == "left_only").sum())

    print("\nMatched image types:")
    print(
        merged.loc[merged["_merge"] == "both", "SeriesDescription"]
        .value_counts(dropna=False)
        .to_string()
    )

    if filename == "calc_case_description_test_set.csv":

        results = []

        for _, row in merged.iterrows():

            if row["_merge"] != "both":
                continue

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

        output = PROJECT_DIR / "calc_test_exact_mapping.csv"
        pd.DataFrame(results).to_csv(output, index=False)

        print("\nSaved:", output)
