#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pathlib
import onnx

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]

FP32_DIR = BASE_DIR / "models" / "fp32"

INPUT_MODEL = FP32_DIR / "w600k_r50.onnx"

OUTPUT_MODEL = FP32_DIR / "w600k_r50_inferred.onnx"

print("\nCreating shape-inferred ArcFace model...\n")

onnx.shape_inference.infer_shapes_path(
    str(INPUT_MODEL),
    str(OUTPUT_MODEL)
)

print("[OK] Shape inference completed")
print(f"[OK] Saved: {OUTPUT_MODEL}")