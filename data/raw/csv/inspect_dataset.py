
import pandas as pd
from pathlib import Path

# Script is running from the CSV directory
CSV_DIR = Path(__file__).resolve().parent

files = [
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv"
]

for filename in files:
    path = CSV_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    if not path.exists():
        print("ERROR: File not found:", path)
        continue

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    if "pathology" in df.columns:
        print("\nPathology distribution:")
        print(df["pathology"].value_counts(dropna=False))

    if "patient_id" in df.columns:
        print("\nUnique patients:", df["patient_id"].nunique())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFirst 3 records:")
    print(df.head(3).to_string(index=False))

print("\nDATASET INSPECTION COMPLETED")
