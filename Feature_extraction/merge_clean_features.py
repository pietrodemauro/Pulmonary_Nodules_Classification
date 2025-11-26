import os
import pandas as pd
import numpy as np

# ==============================================================================
# Configuration
# ==============================================================================

BASE = r"C://Users//pietr//Desktop//Data_Analysis_Data"
FEATURE_DIR = os.path.join(BASE, "Features")

MASK_FILE = os.path.join(FEATURE_DIR, "nodule_features_mask.csv")
ROI_FILE  = os.path.join(FEATURE_DIR, "nodule_features_ROI.csv")

OUTPUT_FILE = os.path.join(FEATURE_DIR, "merged_features_clean.csv")

print("Loading feature CSVs...")
df_mask = pd.read_csv(MASK_FILE)
df_roi  = pd.read_csv(ROI_FILE)

print("Mask feature shape:", df_mask.shape)
print("ROI feature shape :", df_roi.shape)

# ==============================================================================
# 1. Merge (inner join on FILE_NAME + Malignancy_value)
# ==============================================================================

df = pd.merge(
    df_mask,
    df_roi,
    on=["FILE_NAME", "Malignancy_value"],
    how="inner",
    suffixes=("_mask", "_roi")
)

print("\nAfter merge:", df.shape)

# ==============================================================================
# 2. Cleaning
# ==============================================================================

# 2.1 Remove cases where segmentation failed (Physical_Volume_mm3 = 0)
if "Physical_Volume_mm3" in df.columns:
    before = len(df)
    df = df[df["Physical_Volume_mm3"] > 0]
    print(f"Removed {before - len(df)} rows with Physical_Volume_mm3 == 0.")

# 2.2 Remove dummy Gabor column if present
if "Gabor_Mean_F01" in df.columns:
    df = df.drop(columns=["Gabor_Mean_F01"])
    print("Dropped column: Gabor_Mean_F01")

# 2.2 Remove ONE of the target columns
if "Diagnosis_value_mask" in df.columns:
    df = df.drop(columns=["Diagnosis_value_mask"])
    print("Dropped column: Diagnosis_value_mask")

# 2.2 Remove ONE of the target columns
if "Diagnosis_value_roi" in df.columns:
    df = df.drop(columns=["Diagnosis_value_roi"])
    print("Dropped column: Diagnosis_value_roi")

# 2.3 Remove rows that contain NaN (e.g., missing GLCM for tiny nodules)
before = len(df)
df = df.dropna()
print(f"Dropped {before - len(df)} rows with NaNs.")

# 2.4 Reset index
df = df.reset_index(drop=True)

print("\nFinal cleaned dataset shape:", df.shape)

# ==============================================================================
# 3. Save cleaned merged features
# ==============================================================================

df.to_csv(OUTPUT_FILE, index=False)
print(f"\nCleaned merged features saved to:\n{OUTPUT_FILE}")
