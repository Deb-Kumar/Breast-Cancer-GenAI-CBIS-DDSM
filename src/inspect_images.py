
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"
JPEG_DIR = PROJECT_DIR / "data" / "raw" / "jpeg"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

print("Total metadata records:", len(dicom))
print("\nAvailable columns:")
print(dicom.columns.tolist())

print("\nSeries description distribution:")
print(dicom["SeriesDescription"].value_counts(dropna=False))

print("\nJPEG files found:",
      sum(1 for p in JPEG_DIR.rglob("*") if p.is_file()))

print("\nJPEG folder exists:", JPEG_DIR.exists())

print("\nFirst 10 image paths:")
for p in list(JPEG_DIR.rglob("*"))[:10]:
    if p.is_file():
        print(p)
