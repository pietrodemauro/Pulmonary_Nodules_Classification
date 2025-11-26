# -*- coding: utf-8 -*-
"""
Feature Extraction Script
"""

import os
import glob
import pandas as pd
import numpy as np
from scipy.ndimage import convolve

from NiftyIO import readNifty

import SimpleITK as sitk 

# GLCM texture features
from skimage.feature import graycomatrix, graycoprops

# ==============================================================================
# GLCM texture features
# ==============================================================================

HU_MIN, HU_MAX = -1000, 400
GLCM_LEVELS = 8


def glcm_features_3d(volume_roi, volume_mask, min_pixels=5):
    """
    Compute simple GLCM-based texture features for a 3D volume.

    Parameters
    ----------
    volume_roi : np.ndarray
        3D volume of HU values (or preprocessed intensities).
    volume_mask : np.ndarray
        3D binary mask (True/1 = nodule).
    min_pixels : int
        Minimum number of mask pixels per slice required to compute GLCM.

    Returns
    -------
    feats : dict
        Dictionary containing:
        - glcm_contrast
        - glcm_homogeneity
        - glcm_energy
        - glcm_correlation
    """
    feats = {
        "glcm_contrast":    np.nan,
        "glcm_homogeneity": np.nan,
        "glcm_energy":      np.nan,
        "glcm_correlation": np.nan,
    }

    mask_3d = volume_mask > 0
    # Find slices where the mask has enough pixels
    zs = np.where(mask_3d.sum(axis=(0, 1)) > min_pixels)[0]
    if len(zs) == 0:
        return feats

    contrasts, homogs, energys, corrs = [], [], [], []

    distances = [1, 2]
    angles    = [0, np.pi/4, np.pi/2, 3*np.pi/4]

    for z in zs:
        sl  = volume_roi[:, :, z]
        msl = mask_3d[:, :, z]

        if msl.sum() < min_pixels:
            continue

        # Clip and normalize HU
        sl_clipped = np.clip(sl, HU_MIN, HU_MAX)
        sl_norm    = (sl_clipped - HU_MIN) / (HU_MAX - HU_MIN + 1e-6)
        sl_q       = np.floor(sl_norm * (GLCM_LEVELS - 1)).astype(np.uint8)

        # Mask out non-nodule pixels
        sl_q_masked = sl_q.copy()
        sl_q_masked[~msl] = 0

        glcm = graycomatrix(
            sl_q_masked,
            distances=distances,
            angles=angles,
            levels=GLCM_LEVELS,
            symmetric=True,
            normed=True
        )

        contrasts.append(graycoprops(glcm, 'contrast').mean())
        homogs.append(graycoprops(glcm, 'homogeneity').mean())
        energys.append(graycoprops(glcm, 'energy').mean())
        corrs.append(graycoprops(glcm, 'correlation').mean())

    if len(contrasts) == 0:
        return feats

    feats["glcm_contrast"]    = float(np.mean(contrasts))
    feats["glcm_homogeneity"] = float(np.mean(homogs))
    feats["glcm_energy"]      = float(np.mean(energys))
    feats["glcm_correlation"] = float(np.mean(corrs))
    return feats


# ==============================================================================
# ROI features (Histogram + GLCM)
# ==============================================================================

def calcola_nuove_feature(roi_path, mask_path):
    """
    Compute intensity-based and texture features for a nodule ROI.

    Features:
    - Histogram features (32 bins in HU range [-1000, 400], normalized)
    - GLCM texture features (contrast, homogeneity, energy, correlation)
    - (optional) 3D Gabor filter responses (currently commented out)

    Parameters
    ----------
    roi_path : str
        Path to the ROI intensity volume (.nii.gz).
    mask_path : str
        Path to the binary mask volume (.nii.gz).

    Returns
    -------
    features : dict or None
        Dictionary of features for this ROI. None if loading fails.
    """
    try:
        volume_roi, _  = readNifty(roi_path, CoordinateOrder='xyz')
        volume_mask, _ = readNifty(mask_path, CoordinateOrder='xyz')
    except Exception as e:
        print(f"Error reading ROI/mask for {os.path.basename(roi_path)}: {e}")
        return None

    masked_indices = volume_mask > 0
    features = {}

    if np.sum(masked_indices) == 0:
        # Empty mask: return dummy feature set

        NUM_BINS = 32
        for i in range(NUM_BINS):
            features[f'Hist_Bin_{i:02d}'] = 0.0

        features["glcm_contrast"]    = np.nan
        features["glcm_homogeneity"] = np.nan
        features["glcm_energy"]      = np.nan
        features["glcm_correlation"] = np.nan
        return features

    # Extract masked intensities
    masked_values = volume_roi[masked_indices]

    # --- Histogram features ---
    INTENSITY_RANGE = [-1000, 400]
    NUM_BINS = 32

    hist, _ = np.histogram(
        masked_values,
        bins=NUM_BINS,
        range=INTENSITY_RANGE,
        density=True
    )

    for i, count in enumerate(hist):
        features[f'Hist_Bin_{i:02d}'] = float(count)

    # --- GLCM features ---
    glcm_feats = glcm_features_3d(volume_roi, volume_mask)
    features.update(glcm_feats)

    return features


# ==============================================================================
# Mask-based shape features
# ==============================================================================

def calcola_feature_nodulo(file_path):
    """
    Compute 3D shape features from a binary mask (.nii.gz).

    Features:
    - Voxel_Volume: number of voxels inside the mask
    - Physical_Volume_mm3: volume in mm^3
    - Max_3D_Diameter_mm: approximate maximum 3D diameter via bounding box
    - Surface_Area_mm2: surface area (via SimpleITK LabelShapeStatistics)
    - Sphericity: shape compactness measure
    - Elongation: shape elongation from SimpleITK

    Parameters
    ----------
    file_path : str
        Path to mask file (.nii.gz).

    Returns
    -------
    features : dict or None
        Dictionary of shape features. None if loading fails.
    """
    try:
        volume_xyz, metadata = readNifty(file_path, CoordinateOrder='xyz')
    except Exception as e:
        print(f"Error reading mask file {file_path}: {e}")
        return None

    mask_bin = (volume_xyz > 0).astype(np.uint8)
    voxel_volume = np.sum(mask_bin)
    if voxel_volume == 0:
        return {
            'Voxel_Volume': 0,
            'Physical_Volume_mm3': 0.0,
            'Max_3D_Diameter_mm': np.nan,
            'Surface_Area_mm2': np.nan,
            'Sphericity': np.nan,
            'Elongation': np.nan
        }

    spacing = np.array(metadata.spacing)  # (spacing_x, spacing_y, spacing_z)
    voxel_size = spacing[0] * spacing[1] * spacing[2]
    physical_volume = voxel_volume * voxel_size

    # SimpleITK uses (z, y, x) ordering
    volume_zyx = np.transpose(mask_bin, (2, 1, 0))
    sitk_image = sitk.GetImageFromArray(volume_zyx)

    # Set spatial info from metadata
    sitk_image.SetOrigin(metadata.origen)
    sitk_image.SetSpacing(metadata.spacing)
    sitk_image.SetDirection(metadata.direction)

    label_stats = sitk.LabelShapeStatisticsImageFilter()
    label_stats.Execute(sitk_image)

    label_value = 1
    
    max_3d_diameter = np.nan
    surface_area    = np.nan
    sphericity      = np.nan
    elongation      = np.nan
    
    if label_stats.HasLabel(label_value):
        try:
            surface_area = label_stats.GetPerimeter(label_value)

            bbox = label_stats.GetBoundingBox(label_value)
            size_x = bbox[3] * spacing[0]
            size_y = bbox[4] * spacing[1]
            size_z = bbox[5] * spacing[2]
            max_3d_diameter = np.sqrt(size_x**2 + size_y**2 + size_z**2)

            if surface_area > 0:
                sphericity = (np.pi**(1/3) * (6 * physical_volume)**(2/3)) / surface_area

            try:
                elongation = label_stats.GetElongation(label_value)
            except RuntimeError:
                elongation = np.nan

        except Exception as e:
            print(f"Warning: error computing shape statistics for {file_path}: {e}")
            
    features = {
        'Voxel_Volume': int(voxel_volume),
        'Physical_Volume_mm3': physical_volume,
        'Max_3D_Diameter_mm': max_3d_diameter,
        'Surface_Area_mm2': surface_area,
        'Sphericity': sphericity,
        'Elongation': elongation
    }
    return features


# ==============================================================================
# TSV loader
# ==============================================================================

def load_tsv_data(tsv_path):
    """
    Load TSV metadata and return a cleaned DataFrame.

    Expected columns in the raw TSV:
    - 0: patient_id
    - 1: nodule_id
    - 3: coordX
    - 4: coordY
    - 5: coordZ
    - 6: diameter_mm
    - 16: Malignancy_value
    """
    print(f"Loading TSV data from: {tsv_path}")
    try:
        df = pd.read_csv(tsv_path, sep='\t', header=None, decimal=',')
        df = df.rename(columns={
            0:  'patient_id',
            1:  'nodule_id',
            3:  'coordX',
            4:  'coordY',
            5:  'coordZ',
            6:  'diameter_mm',
            14: 'Diagnosis_value',
            16: 'Malignancy_value'
        })

        # Normalize ID columns as strings
        df["patient_id"] = df["patient_id"].astype(str).str.strip()
        df["nodule_id"]  = df["nodule_id"].astype(str).str.strip()

        return df

    except FileNotFoundError:
        print(f"ERROR: TSV file not found at {tsv_path}. Cannot extract ROI metadata.")
        return None
    except Exception as e:
        print(f"ERROR reading TSV file {tsv_path}: {e}")
        return None


# ==============================================================================
# Main extraction loop over all nodules
# ==============================================================================

def estrai_feature_da_cartella(roi_folder, mask_folder, meta_tsv_path):
    """
    Iterate over all .nii.gz masks in mask_folder and:

    - Build shape features from the mask (df1)
    - Build intensity & texture features from ROI (df2)

    Using:
    - ROI images in roi_folder (same filenames as masks)
    - Metadata from TSV (for malignancy labels)
    """
    mask_file_paths = glob.glob(os.path.join(mask_folder, "*.nii.gz"))
    
    nodules_df = load_tsv_data(meta_tsv_path)
    if nodules_df is None:
        print("Execution aborted due to missing TSV data.")
        return pd.DataFrame(), pd.DataFrame()
    
    if not mask_file_paths:
        print(f"No .nii.gz files found in mask folder: {mask_folder}. Check the path.")
        return pd.DataFrame(), pd.DataFrame()

    data1 = []  # mask-based shape features
    data2 = []  # ROI-based intensity/texture features

    print(f"Found {len(mask_file_paths)} .nii.gz mask files. Starting feature extraction...")
    for i, mask_path in enumerate(mask_file_paths):
        file_name = os.path.basename(mask_path)
        print("DEBUG: processing file:", file_name)
        
        roi_path = os.path.join(roi_folder, file_name)
        if not os.path.exists(roi_path):
            print(f"Original ROI file not found for mask {file_name}. Skipping.")
            continue
        
        patient_id = file_name.split('_R_')[0]
        nodule_id_str = file_name.split('_R_')[-1].split('.')[0]

        # Match TSV row by patient_id + nodule_id
        nodule_rows = nodules_df[nodules_df['patient_id'] == patient_id]
        if nodule_rows.empty:
            print(f"Warning: patient {patient_id} not found in TSV. Skipping {file_name}.")
            continue
            
        row = nodule_rows[nodule_rows['nodule_id'] == nodule_id_str]
        if row.empty:
            print(f"Warning: malignancy data missing for nodule {file_name}. Skipping.")
            continue
            
        row = row.iloc[0]
        malignancy = row['Malignancy_value']
        diagnosis = row['Diagnosis_value']
        
        # Mask-based shape features
        features1 = calcola_feature_nodulo(mask_path)
        # ROI-based intensity + texture features
        features2 = calcola_nuove_feature(roi_path, mask_path)
        
        if features1 is not None:
            features1['FILE_NAME'] = file_name
            features1['Malignancy_value'] = malignancy
            features1['Diagnosis_value'] = diagnosis
            data1.append(features1)
        
        if features2 is not None:
            features2['FILE_NAME'] = file_name
            features2['Malignancy_value'] = malignancy
            features2['Diagnosis_value'] = diagnosis
            data2.append(features2)
    
    print("DEBUG: building DataFrames")
    df1 = pd.DataFrame(data1)
    df2 = pd.DataFrame(data2)
    
    if df1.empty:
        print("No mask-based features extracted successfully.")
    if df2.empty:
        print("No ROI-based features extracted successfully.")

    if not df1.empty:
        cols1 = ['FILE_NAME', 'Malignancy_value','Diagnosis_value'] + [
            col for col in df1.columns if col not in ['FILE_NAME', 'Malignancy_value','Diagnosis_value']
        ]
        df1 = df1[cols1]
    
    if not df2.empty:
        cols2 = ['FILE_NAME', 'Malignancy_value','Diagnosis_value'] + [
            col for col in df2.columns if col not in ['FILE_NAME', 'Malignancy_value','Diagnosis_value']
        ]
        df2 = df2[cols2]
    
    print("\n Feature extraction completed.")
    return df1, df2


# ==============================================================================
# Script entry point
# ==============================================================================

if __name__ == '__main__':
    # Base folder of your project
    BASE = r'C://Users//pietr//Desktop//Data_Analysis_Data'
    
    # Folder containing intensity volumes (.nii.gz)
    ROI_FOLDER  = os.path.join(BASE, "VOIs", "image")
    # Folder containing corresponding masks (.nii.gz)
    MASK_FOLDER = os.path.join(BASE, "Segmentation_Masks_Otsu_ROI")
    # TSV metadata file (patient_id, nodule_id, malignancy, coordinates, ...)
    META_TSV     = os.path.join(BASE, 'MetadatabyNoduleMaxVoting.txt')
    
    if not os.path.exists(MASK_FOLDER):
        print(f"\n ERROR: Mask folder '{MASK_FOLDER}' does not exist.")
        print("Please update MASK_FOLDER to a valid path.")
    else:
        df_feature_mask, df_feature_roi = estrai_feature_da_cartella(
            ROI_FOLDER, MASK_FOLDER, META_TSV
        )
        
        features_out_dir = os.path.join(BASE, 'Features')
        os.makedirs(features_out_dir, exist_ok=True)

        if not df_feature_mask.empty:
            print("\nMask-based features (first 5 rows):")
            print(df_feature_mask.head())
            output_file_mask = os.path.join(features_out_dir, 'nodule_features_mask.csv')
            df_feature_mask.to_csv(output_file_mask, index=False)
            print(f"\nMask features saved to: {output_file_mask}")
            
        if not df_feature_roi.empty:
            print("\nROI-based features (first 5 rows):")
            print(df_feature_roi.head())
            output_file_roi = os.path.join(features_out_dir, 'nodule_features_ROI.csv')
            df_feature_roi.to_csv(output_file_roi, index=False)
            print(f"\nROI features saved to: {output_file_roi}")
