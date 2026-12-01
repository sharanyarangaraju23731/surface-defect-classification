"""Classify one image with the model saved by run.py.

Usage:
    python predict.py path/to/image.bmp
"""
import sys

import cv2
import joblib
import numpy as np

from src.features import GROUPS, extract_all

if len(sys.argv) != 2:
    sys.exit("Usage: python predict.py <image_path>")

bundle = joblib.load("results/model.joblib")
img = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
if img is None:
    sys.exit(f"Could not read image: {sys.argv[1]}")
img = cv2.resize(img, (bundle["size"], bundle["size"]), interpolation=cv2.INTER_AREA)
feats = extract_all(img)
x = np.hstack([feats[g] for g in GROUPS])[None]
print("Predicted class:", bundle["model"].predict(x)[0])
