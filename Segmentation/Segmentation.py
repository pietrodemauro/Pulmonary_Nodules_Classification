
### IMPORT PY LIBRARIES
import numpy as np
import os
import pandas as pd
from skimage.filters import threshold_otsu
from skimage import morphology as Morpho
from scipy.ndimage import filters as filt

from NiftyIO import readNifty, saveNifty 

# ==============================================================================
# I. Configuration and parameters
# ==============================================================================

# Base path
BaseDataFolder = r'C://Users//pietr//Desktop//Data_Analysis_Data' 
InputFolder = os.path.join(BaseDataFolder, 'VOIs', 'image')
OutputFolder = BaseDataFolder 

# Directories and files
TSV_FILE = os.path.join(BaseDataFolder, 'MetadatabyNoduleMaxVoting.txt')
OutputFolder_Otsu = os.path.join(OutputFolder, 'Segmentation_Masks_Otsu_ROI')
OutputFolder_Fixed = os.path.join(OutputFolder, 'Segmentation_Masks_FixedTh_ROI')
GTFolder = os.path.join(BaseDataFolder, 'VOIs', 'nodule_mask')

# output directories
os.makedirs(OutputFolder_Otsu, exist_ok=True)
os.makedirs(OutputFolder_Fixed, exist_ok=True)


#Hyperparameter
ROI_PERCENTAGE_OF_VOLUME_CUBEROOT = 0.55

# ----------------------------------------------------------------------
# 1. Load of the TSV file
# ----------------------------------------------------------------------

def load_tsv_data(tsv_path):
    """Load the TSV file and returns the dataframe"""
    print(f"Loading TSV data from: {tsv_path}")

    try:

        df = pd.read_csv(tsv_path, sep='\t', header=None, decimal=',') 

        df = df.rename(columns={0: 'patient_id'})

        df = df.rename(columns={1: 'nodule_id'})
        
        df = df.rename(columns={3: 'coordX'})
        df = df.rename(columns={4: 'coordY'})
        df = df.rename(columns={5: 'coordZ'})
        df = df.rename(columns={6: 'diameter_mm'})

        return df
    except FileNotFoundError:
        print(f"ERRORE: TSV file not found")
        return None
    except Exception as e:
        print(f"ERRORE in the TSV reading: {e}")
        return None

NODULES_DF = load_tsv_data(TSV_FILE)
if NODULES_DF is None:
    print("Execution aborted due to missing TSV data.")
    exit()


def extract_nodule_roi(volume, metadata): 
    """
    Extracts the nodule ROI (a cube) from the 3D volume.
    The ROI is centered on the image and uses a diameter calculated 
    as a percentage of the volume's cube root (in mm^3).
    Returns the cropped ROI and its cropping coordinates.
    """
    
    # 1. Define ROI dimensions
    
    # The center of the volume is the image center in Voxel/Index coordinates
    center_voxel = np.array(volume.shape) // 2
    
    # Get Spacing (mm size of a voxel)
    spacing = np.array(metadata.GetSpacing())

    # Calculate the total physical volume in mm^3
    # Total physical dimensions in mm (X_dim * spacing_x, Y_dim * spacing_y, Z_dim * spacing_z)
    dimensions_mm = np.array(volume.shape) * spacing
    total_volume_mm3 = np.prod(dimensions_mm)
    
    # Calculate the equivalent side length (cube root of the total volume)
    volume_cubed_root = total_volume_mm3**(1/3)
    
    # Calculate the diameter as a percentage of the equivalent side length
    diameter = volume_cubed_root * ROI_PERCENTAGE_OF_VOLUME_CUBEROOT
    size_mm = np.array([diameter, diameter, diameter]) 
        
    # 2. Conversion from mm (World) to Voxel (Index)
    
    # Calculate the desired ROI radius in voxels
    radius_voxels_float = (size_mm / 2.0) / spacing
    radius_voxels = np.round(radius_voxels_float).astype(int)
    
    # 3. Cropping with Clamping
    
    x_min = max(0, center_voxel[0] - radius_voxels[0])
    x_max = min(volume.shape[0], center_voxel[0] + radius_voxels[0])
    y_min = max(0, center_voxel[1] - radius_voxels[1])
    y_max = min(volume.shape[1], center_voxel[1] + radius_voxels[1])
    z_min = max(0, center_voxel[2] - radius_voxels[2])
    z_max = min(volume.shape[2], center_voxel[2] + radius_voxels[2])
    
    roi = volume[x_min:x_max, y_min:y_max, z_min:z_max]
    
    # 4. VALIDITY CHECK
    if 0 in roi.shape or roi.size == 0:
        # File name is no longer available in this function
        print(f"WARNING: Cropped ROI is empty or invalid. Returning dummy array.") 
        dummy_roi = np.zeros((1, 1, 1), dtype=volume.dtype)

        return dummy_roi, (0, 1, 0, 1, 0, 1) 

    # Return the ROI and cropping coordinates in (X_min, X_max, Y_min, Y_max, Z_min, Z_max) order
    return roi, (x_min, x_max, y_min, y_max, z_min, z_max)

# ==============================================================================
# II. Mask Generation
# ==============================================================================

def process_and_save_segmentation_roi(nii_filename, input_dir, output_otsu_dir, output_fixed_dir):
    
    print(f"Processing {nii_filename}")
    
    NiiFile_Path = os.path.join(input_dir, nii_filename)
    
    # 1. load the volume
    try:
        niiROI_nodule, niimetada = readNifty(NiiFile_Path)
        original_shape = niiROI_nodule.shape # Save the original
    except Exception as e:
        print(f"Error reading {nii_filename}: {e}. Skipping.")
        return

    # 2. Extract nodule's ROI
    niiROICrop_np, crop_coords = extract_nodule_roi(niiROI_nodule, niimetada)
    
    # If volume ROI is empty, skip
    if niiROI_nodule.size == 0:
        print(f"Skipping {nii_filename}: ROI is empty.")
        return
    
    ### 1. PRE-PROCESSING
    # 1.1 Gaussian Filtering
    sig = 0.8
    niiROICropGauss_np = filt.gaussian_filter(niiROICrop_np, sigma=sig) 
    VolumeToSegment_np = niiROICropGauss_np
    # 1.2 MedFilter
    # sze=3
    # niiROICropMedian_np = filt.median_filter(niiROI_nodule, sze)
    # VolumeToSegment_np = niiROICropMedian_np
    ###
    
    ### 3. BINARIZATION - OTSU
    Th_Otsu = threshold_otsu(VolumeToSegment_np)
    niiROISeg_Otsu = VolumeToSegment_np > Th_Otsu

    ### 4. BINARIZATION - FIXED THRESHOLD (Esempio: -400 HU)
    Th_Fixed = -400 
    niiROISeg_Fixed = VolumeToSegment_np > Th_Fixed
    
    # 3.1  Opening 
    szeOp=2
    se=Morpho.cube(szeOp)
    niiROISeg_Otsu_Open = Morpho.binary_opening(niiROISeg_Otsu, se)
    niiROISeg_Fixed_Open = Morpho.binary_opening(niiROISeg_Fixed, se)

    # 3.2  Closing 
    szeCl=1
    se=Morpho.cube(szeCl)
    niiROISeg_Otsu_Close = Morpho.binary_closing(niiROISeg_Otsu_Open, se)
    niiROISeg_Fixed_Close = Morpho.binary_closing(niiROISeg_Fixed_Open, se)

    ### 4. Put the mask back on the original volume
    # Initialization of the origianl volume all to zero
    niiROISegFull_Otsu_np = np.zeros(original_shape, dtype=np.uint8)
    niiROISegFull_Fixed_np = np.zeros(original_shape, dtype=np.uint8)
    # Get ZYX coordinates
    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

    niiROISegFull_Otsu_np[z_min:z_max, y_min:y_max, x_min:x_max] = niiROISeg_Otsu_Close
    niiROISegFull_Fixed_np[z_min:z_max, y_min:y_max, x_min:x_max] = niiROISeg_Fixed_Close
    

    ### 5. Mask saving
    
    # Saves Otsu mask
    output_path_otsu = os.path.join(output_otsu_dir, nii_filename)
    
    niiROISeg_Otsu_int = niiROISegFull_Otsu_np.astype(np.int16)
    
    saveNifty(niiROISeg_Otsu_int, niimetada, output_path_otsu) 

    # Saves Fixed threshold mask
    output_path_fixed = os.path.join(output_fixed_dir, nii_filename)

    niiROISeg_Fixed_int = niiROISegFull_Fixed_np.astype(np.int16)
    saveNifty(niiROISeg_Fixed_int, niimetada, output_path_fixed)


# Loads all the files .nii.gz from the input folder
try:
    all_files = os.listdir(InputFolder)
    nii_files_to_process = [f for f in all_files if f.endswith('.nii.gz')]
    
    if not nii_files_to_process:
        print(f"WARNING: No file '.nii.gz' found in {InputFolder}")
except FileNotFoundError:
    print(f"ERROR: Input folder not found: {InputFolder}")
    nii_files_to_process = []


# Execute mask generation
print("--- START MASK GENERATION (ROI-based) ---")
for filename in nii_files_to_process:
    process_and_save_segmentation_roi(filename, InputFolder, OutputFolder_Otsu, OutputFolder_Fixed)
print("--- MASK GENERATION COMPLETE ---")


# ==============================================================================
# II. Evaluation metrics
# ==============================================================================

print("\n--- START METRICS COMPUTATION ---")

######## 1. Metrics definition

def dice_similarity_coefficient(mask_pred, mask_gt):
    """Compute the Dice Similarity Coefficient (DSC)."""

    intersection = np.sum(mask_pred * mask_gt)
    sum_volumes = np.sum(mask_pred) + np.sum(mask_gt)
    
    # Prevent zero division
    if sum_volumes == 0:
        return 1.0
    
    return (2. * intersection) / sum_volumes

def volumetric_overlap_error(mask_pred, mask_gt):
    """Compute Volumetric Overlap Error (VOE)."""
    
    intersection = np.sum(mask_pred * mask_gt)
    union = np.sum(mask_pred) + np.sum(mask_gt) - intersection
    
    if union == 0:
        return 0.0
        
    jaccard = intersection / union
    return 1.0 - jaccard

def jaccard_similarity(mask_pred, mask_gt):
    """Compute Jaccard Similarity (IoU)."""

    intersection = np.sum(mask_pred * mask_gt)
    union = np.sum(mask_pred) + np.sum(mask_gt) - intersection
    
    if union == 0:
        return 1.0
        
    return intersection / union

def compute_metrics(mask_pred, mask_gt):
    """Compute all the metrics"""
    dsc = dice_similarity_coefficient(mask_pred, mask_gt)
    voe = volumetric_overlap_error(mask_pred, mask_gt)
    jaccard = jaccard_similarity(mask_pred, mask_gt)
    or_value = over_segmentation_rate(mask_pred, mask_gt)
    
    return {'Dice': dsc, 'VOE': voe, 'Jaccard': jaccard, 'OR': or_value}

def over_segmentation_rate(mask_pred, mask_gt):
    """
    Compute l'Over-segmentation Rate (OR).
    """
    mask_pred = mask_pred.astype(np.float32)
    
    intersection = np.sum(mask_pred * mask_gt)
    
    volume_pred = np.sum(mask_pred)
    
    if volume_pred == 0:
        return 0.0
        
    over_segmentation = volume_pred - intersection 
    
    or_rate = over_segmentation / volume_pred
    
    return or_rate

######## 2. Iteration

def evaluate_segmentation_folder(seg_folder, gt_folder, method_name):
    """Execute evaluation"""
    results = {}
    
    # Files in the folder
    seg_files = [f for f in os.listdir(seg_folder) if f.endswith('.nii.gz')]
    
    print(f"\nEvaluating {method_name} ({len(seg_files)} files)...")

    for filename in seg_files:
        
        #print("Evaluating file: ",filename)
        
        seg_path = os.path.join(seg_folder, filename)
        gt_path = os.path.join(gt_folder, filename)
        
        # 1. Load segmentation mask
        try:
            mask_pred, _ = readNifty(seg_path)
            # 2. Load the Ground Truth
            mask_gt, _ = readNifty(gt_path)
            #print("Uploaded masks of file: ", filename)
        except Exception as e:
            print(f"Skipping {filename}: Error loading mask ({e})")
            continue

        mask_pred = mask_pred > 0
        mask_gt = mask_gt > 0
        
        # 3. Compute metrics
        metrics = compute_metrics(mask_pred, mask_gt)
        results[filename] = metrics
        
        # print of the results
        if method_name == 'Otsu Threshold':
            print(f"  {filename}: Dice={metrics['Dice']:.4f}, VOE={metrics['VOE']:.4f}, Jaccard={metrics['Jaccard']:.4f}, OR={metrics['OR']:.4f}")

    # Average computation
    if results:
        all_dice = [r['Dice'] for r in results.values()]
        all_voe = [r['VOE'] for r in results.values()]
        all_jaccard = [r['Jaccard'] for r in results.values()]
        all_or = [r['OR'] for r in results.values()]
        
        avg_metrics = {
            'Avg_Dice': np.mean(all_dice),
            'Avg_VOE': np.mean(all_voe),
            'Avg_Jaccard': np.mean(all_jaccard),
            'Avg_or': np.mean(all_or),
        }
        
        print(f"\n--- AVERAGE RESULTS FOR {method_name} ---")
        print(f"Average Dice: {avg_metrics['Avg_Dice']:.4f}")
        print(f"Average VOE: {avg_metrics['Avg_VOE']:.4f}")
        print(f"Average Jaccard: {avg_metrics['Avg_Jaccard']:.4f}")
        print(f"Average OR: {avg_metrics['Avg_or']:.4f}")
        print("-----------------------------------")

    return results


# Validation execution
results_otsu = evaluate_segmentation_folder(OutputFolder_Otsu, GTFolder, "Otsu Threshold")
results_fixed = evaluate_segmentation_folder(OutputFolder_Fixed, GTFolder, "Fixed Threshold (-400 HU)")


print("\n--- METRICS COMPUTATION COMPLETE ---")