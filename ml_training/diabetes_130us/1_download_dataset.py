"""
Step 1: Download Diabetes 130-US Hospitals Dataset (1999-2008)
Source: UCI Machine Learning Repository
101,766 patient encounters across 130 US hospitals
"""
import os
import urllib.request
import zipfile

DATA_DIR = "data"
ZIP_PATH = os.path.join(DATA_DIR, "dataset_diabetes.zip")
OUTPUT_CSV = os.path.join(DATA_DIR, "diabetic_data.csv")
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"


def download():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(OUTPUT_CSV):
        print(f"✓ Dataset already exists at {OUTPUT_CSV} — skipping download.")
        return

    print("Downloading Diabetes 130-US Hospitals dataset from UCI...")
    print(f"  URL: {UCI_URL}")

    try:
        urllib.request.urlretrieve(UCI_URL, ZIP_PATH)
        print("✓ Download complete.")
    except Exception as e:
        print(f"✗ Download failed: {e}")
        print("\nManual download instructions:")
        print("  1. Visit: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008")
        print("  2. Download dataset_diabetes.zip")
        print("  3. Extract diabetic_data.csv into the data/ folder")
        return

    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATA_DIR)
    os.remove(ZIP_PATH)

    # The zip contains dataset_diabetes/diabetic_data.csv
    extracted = os.path.join(DATA_DIR, "dataset_diabetes", "diabetic_data.csv")
    if os.path.exists(extracted):
        import shutil
        shutil.move(extracted, OUTPUT_CSV)
        shutil.rmtree(os.path.join(DATA_DIR, "dataset_diabetes"), ignore_errors=True)

    if os.path.exists(OUTPUT_CSV):
        import pandas as pd
        df = pd.read_csv(OUTPUT_CSV)
        print(f"\n✓ Dataset saved to: {OUTPUT_CSV}")
        print(f"  Rows   : {len(df):,}")
        print(f"  Columns: {len(df.columns)}")
        print(f"\nTarget distribution (readmitted):")
        print(df["readmitted"].value_counts().to_string())
    else:
        print("✗ Could not locate diabetic_data.csv after extraction.")


if __name__ == "__main__":
    download()
