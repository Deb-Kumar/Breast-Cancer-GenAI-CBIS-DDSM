
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_DIR / "data" / "raw" / "csv"

dicom = pd.read_csv(CSV_DIR / "dicom_info.csv")

dicom["patient_id"] = (
    dicom["PatientID"]
    .astype(str)
    .str.extract(r"(P_\d+)", expand=False)
)

# Inspect one patient without an explicitly labelled full mammogram
# and one patient with an explicitly labelled full mammogram.
for patient in ["P_00038", "P_00041"]:

    records = dicom[dicom["patient_id"] == patient].copy()

    print("\n" + "=" * 90)
    print("PATIENT:", patient)
    print("=" * 90)

    columns = [
        "PatientID",
        "SeriesDescription",
        "Modality",
        "Laterality",
        "SeriesNumber",
        "InstanceNumber",
        "Rows",
        "Columns",
        "image_path",
        "file_path"
    ]

    print(records[columns].to_string(index=False))
