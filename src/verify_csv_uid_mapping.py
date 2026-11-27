
import pandas as pd
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

# Extract DICOM folder UID from metadata image paths
dicom["folder_uid"] = dicom["image_path"].astype(str).str.extract(
    r"jpeg[/\\]([^/\\]+)[/\\]",
    expand=False
)

csv_files = [
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv"
]

for filename in csv_files:

    cases = pd.read_csv(CSV_DIR / filename)

    # Extract folder UID from original DICOM image path
    cases["folder_uid"] = cases["image file path"].astype(str).str.extract(
        r"([^/\\]+)[/\\][^/\\]+\.dcm$",
        flags=re.IGNORECASE,
        expand=False
    )

    # Match exact folder UID
    merged = cases.merge(
        dicom,
        on="folder_uid",
        how="left",
        suffixes=("_csv", "_metadata")
    )

    matched = merged["image_path"].notna()

    print("\n" + "=" * 75)
    print(filename)
    print("=" * 75)

    print("CSV cases:", len(cases))
    print("Cases with extracted UID:", cases["folder_uid"].notna().sum())
    print("Cases with metadata match:", matched.sum())
    print("Cases without metadata match:", (~matched).sum())

    if matched.any():
        print("\nMatched SeriesDescription:")
        print(
            merged.loc[matched, "SeriesDescription"]
            .value_counts(dropna=False)
            .to_string()
        )
