# Pulmonary Nodule Classification
This works is a university project for the curse of "Data Analysis, Optimization and Decision Making" of the Universitat Autonoma de Barcelona (UAB). The aim is to segment and classify nodules starting from their CT images.
The dataset is the LUNA 16, sub-dataset of the LIDC-IDRI dataset.
In this project we segment the nodules, we extract relevant features and we classify them. We perform two kinds of classifications: a binary classification (malign/benign) and a multiclass classification (5levels of malignancy from 1 to 5).

## DISCLAIMER
This project has a didactic purpose only. It is far from being a relaiable instrument for pulmonary noduls classification. Additionally, there can be errors in the code, so beware of using them.

## Execution order
Codes must be executed in the following order:
1. Segmentation.py
2. Feature_extraction_glcm.py
3. merge_clean_features.py (for multi-class classification) or merge_clean_features_binary.py (for binary classification)
4. classification_py_multiclass.py or classification_py_binary.py

## Dependencies
The code mus be modified adding the correct local path for the dataset and using the desired output files path
