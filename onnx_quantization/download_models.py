#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""download_models.py
Utility script that downloads the InsightFace "buffalo_l" release (which bundles
SCRFD‑10G and ArcFace‑w600k_r50) and extracts the two ONNX files into the
project's `models/fp32` directory.
"buffalo_l/det_10g.onnx",
"buffalo_l/w600k_r50.onnx"
"""

import os
import urllib.request
import zipfile
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "onnx_quantization"
FP32_DIR = os.path.join(BASE_DIR, "models", "fp32")
ZIP_PATH = os.path.join(BASE_DIR, "buffalo_l.zip")
EXTRACT_ROOT = os.path.join(BASE_DIR, "tmp_extracted")

os.makedirs(FP32_DIR, exist_ok=True)

ZIP_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
print(f"Downloading {ZIP_URL} …")
urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
print(f"Saved to {ZIP_PATH}")

os.makedirs(EXTRACT_ROOT, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
    needed = ["buffalo_l/det_10g.onnx", "buffalo_l/w600k_r50.onnx"]
    for name in needed:
        if name in zip_ref.namelist():
            zip_ref.extract(name, EXTRACT_ROOT)
            print(f"Extracted {name}")
        else:
            raise FileNotFoundError(f"{name} not found in the zip archive")

for src_rel in needed:
    src = os.path.join(EXTRACT_ROOT, src_rel)
    dst = os.path.join(FP32_DIR, os.path.basename(src_rel))
    shutil.move(src, dst)
    print(f"Moved {os.path.basename(src_rel)} → {FP32_DIR}")

shutil.rmtree(EXTRACT_ROOT, ignore_errors=True)
os.remove(ZIP_PATH)
print("Cleanup complete. ✅ FP32 models are now in:", FP32_DIR)
