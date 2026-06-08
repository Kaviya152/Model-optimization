#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Production-Grade ONNX Runtime Static INT8 Quantization
for InsightFace SCRFD + ArcFace models.

Features:
    - Static INT8 PTQ for SCRFD
    - Dynamic INT8 Quantization for ArcFace
    - Separate SCRFD and ArcFace datasets
    - Calibration dataset validation
    - Corrupted image filtering
    - Production-safe telemetry
    - ONNX graph validation
    - Sanity-check inference
"""

import os
import time
import random
import gc

# Thread and memory optimization for CPU calibration/quantization
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import pathlib

import numpy as np
from PIL import Image

import onnx
import onnxruntime as ort

# =============================================================================
# WINDOWS FILE-LOCK MONKEYPATCH
# =============================================================================

import onnxruntime.quantization.quant_utils as quant_utils


def patched_load_model_with_shape_infer(model_path):

    import onnx
    from pathlib import Path

    path = Path(model_path)

    inferred_model_path = quant_utils.generate_identified_filename(
        path,
        "-inferred"
    )

    # Run shape inference
    try:

        onnx.shape_inference.infer_shapes_path(
            str(path),
            str(inferred_model_path)
        )

    except Exception as e:

        print(f"Shape inference warning: {e}")

    # Load inferred model
    model = onnx.load(inferred_model_path.as_posix())

    quant_utils.add_infer_metadata(model)

    # Try removing temp file safely
    try:

        if inferred_model_path.exists():
            inferred_model_path.unlink()

    except Exception as e:

        print(
            f"\n[Windows Lock Bypass] "
            f"Caught PermissionError unlinking "
            f"{inferred_model_path.name}: {e}"
        )

        print(
            "Continuing safely as this does not impact quantization."
        )

    return model


# Apply monkeypatch everywhere
quant_utils.load_model_with_shape_infer = patched_load_model_with_shape_infer

try:

    import onnxruntime.quantization.quantize as quantize

    quantize.load_model_with_shape_infer = (
        patched_load_model_with_shape_infer
    )

except ImportError:
    pass

try:

    import onnxruntime.quantization.calibrate as calibrate

    calibrate.load_model_with_shape_infer = (
        patched_load_model_with_shape_infer
    )

except ImportError:
    pass

# =============================================================================
# QUANTIZATION IMPORTS
# =============================================================================

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
    quantize_dynamic,
)

# =============================================================================
# REPRODUCIBILITY
# =============================================================================

random.seed(42)

# =============================================================================
# CONFIGURATION
# =============================================================================

MAX_CALIBRATION_SAMPLES = 50

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]

MODEL_ROOT = BASE_DIR / "models"

FP32_ROOT = MODEL_ROOT / "fp32"

INT8_ROOT = MODEL_ROOT / "int8"

INT8_ROOT.mkdir(parents=True, exist_ok=True)

# =============================================================================
# MODEL PATHS
# =============================================================================

SCRFD_ONNX = FP32_ROOT / "det_10g.onnx"

ARCFACE_ONNX = FP32_ROOT / "w600k_r50.onnx"

SCRFD_INT8 = INT8_ROOT / "scrfd_10g_quant.onnx"

ARCFACE_INT8 = INT8_ROOT / "arcface_r50_quant.onnx"

# =============================================================================
# DATASETS
# =============================================================================

DATA_ROOT = BASE_DIR / "data" / "calibration"

SCRFD_DATASET = DATA_ROOT / "scrfd_scenes"

ARCFACE_DATASET = DATA_ROOT / "arcface_crops"

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tiff"
}

# =============================================================================
# IMAGE VALIDATION
# =============================================================================


def validate_scrfd_image(img: Image.Image):

    width, height = img.size

    # Reject tiny images
    if width < 640 or height < 480:
        return False

    # Reject grayscale
    if img.mode != "RGB":
        return False

    arr = np.array(img)

    # Reject mostly black frames
    if arr.mean() < 10:
        return False

    return True


def validate_arcface_image(img: Image.Image):

    width, height = img.size

    # Face crops should roughly be square
    aspect_ratio = width / max(height, 1)

    if aspect_ratio < 0.7 or aspect_ratio > 1.3:
        return False

    # Reject tiny crops
    if width < 50 or height < 50:
        return False

    if img.mode != "RGB":
        return False

    arr = np.array(img)

    # Reject empty images
    if arr.mean() < 10:
        return False

    return True

# =============================================================================
# IMAGE COLLECTION
# =============================================================================


def collect_images(dataset_path, validator_fn):

    if not dataset_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    valid_images = []

    skipped = 0

    for root, _, files in os.walk(dataset_path):

        for file in files:

            path = pathlib.Path(root) / file

            if path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            try:

                img = Image.open(path).convert("RGB")

                if validator_fn(img):

                    valid_images.append(path)

                else:

                    skipped += 1

            except Exception:

                skipped += 1

    random.shuffle(valid_images)

    print(f"\nDataset: {dataset_path.name}")

    print(f"Valid Images : {len(valid_images)}")

    print(f"Skipped      : {skipped}")

    return valid_images

# =============================================================================
# MODEL INSPECTION
# =============================================================================


def inspect_model(model_path):

    print("\n" + "=" * 80)

    print(f"INSPECTING MODEL: {model_path.name}")

    print("=" * 80)

    model = onnx.load(str(model_path))

    onnx.checker.check_model(model)

    print("[OK] ONNX graph validation successful")

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"]
    )

    print("\nINPUTS:")

    for inp in session.get_inputs():

        print(f"  Name  : {inp.name}")

        print(f"  Shape : {inp.shape}")

        print(f"  Type  : {inp.type}")

    print("\nOUTPUTS:")

    for out in session.get_outputs():

        print(f"  Name  : {out.name}")

        print(f"  Shape : {out.shape}")

        print(f"  Type  : {out.type}")

    return session

# =============================================================================
# PREPROCESSING
# =============================================================================


def preprocess_scrfd(img_path):

    img = Image.open(img_path).convert("RGB")

    img = img.resize((640, 640), Image.BILINEAR)

    arr = np.array(img).astype(np.float32)

    arr = (arr - 127.5) / 128.0

    arr = np.transpose(arr, (2, 0, 1))

    arr = np.expand_dims(arr, axis=0)

    return arr


def preprocess_arcface(img_path):

    img = Image.open(img_path).convert("RGB")

    img = img.resize((112, 112), Image.BILINEAR)

    arr = np.array(img).astype(np.float32)

    arr = (arr - 127.5) / 127.5

    arr = np.transpose(arr, (2, 0, 1))

    arr = np.expand_dims(arr, axis=0)

    return arr

# =============================================================================
# CALIBRATION DATA READER
# =============================================================================


class GenericCalibrationReader(CalibrationDataReader):

    def __init__(self, image_paths, preprocess_fn, input_name):

        self.image_paths = image_paths

        self.preprocess = preprocess_fn

        self.input_name = input_name

        self.index = 0

        self.total = len(image_paths)

    def get_next(self):

        while self.index < self.total:

            img_path = self.image_paths[self.index]

            self.index += 1

            try:

                tensor = self.preprocess(img_path)

                return {
                    self.input_name: tensor
                }

            except Exception as e:

                print(f"Skipping corrupted image: {img_path}")

                print(f"Reason: {e}")

        return None

    def rewind(self):

        self.index = 0

# =============================================================================
# STATIC / DYNAMIC QUANTIZATION
# =============================================================================


def run_quantization(
    label,
    fp32_model,
    int8_model,
    image_paths,
    preprocess_fn,
    quantize_type="static",
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    per_channel=False,
):

    print("\n" + "=" * 80)

    print(
        f"STARTING QUANTIZATION: "
        f"{label} ({quantize_type.upper()})"
    )

    print("=" * 80)

    session = inspect_model(fp32_model)

    input_name = session.get_inputs()[0].name

    print(f"\nDetected Input Name: {input_name}")

    # Windows lock fix
    del session

    gc.collect()

    # Remove stale inferred model
    inferred_path = str(fp32_model).replace(
        ".onnx",
        "-inferred.onnx"
    )

    if os.path.exists(inferred_path):

        try:

            os.remove(inferred_path)

        except Exception as e:

            print(
                f"Warning: Could not remove "
                f"stale inferred model: {e}"
            )

    start = time.time()

    # =========================================================================
    # DYNAMIC QUANTIZATION
    # =========================================================================

    if quantize_type.lower() == "dynamic":

        quantize_dynamic(
            model_input=str(fp32_model),
            model_output=str(int8_model),

            weight_type=weight_type,

            per_channel=per_channel,

            reduce_range=False,

            extra_options={
                "DisableShapeInference": True
            }
        )

    # =========================================================================
    # STATIC QUANTIZATION
    # =========================================================================

    else:

        reader = GenericCalibrationReader(
            image_paths=image_paths,
            preprocess_fn=preprocess_fn,
            input_name=input_name,
        )

        print(f"\nCalibration Samples: {len(image_paths)}")

        quantize_static(
            model_input=str(fp32_model),
            model_output=str(int8_model),

            calibration_data_reader=reader,

            quant_format=quant_format,

            activation_type=activation_type,
            weight_type=weight_type,

            calibrate_method=CalibrationMethod.MinMax,

            per_channel=per_channel,
            reduce_range=False,

            extra_options={
                "DisableShapeInference": True
            }
        )

    elapsed = time.time() - start

    print("\n✓ Quantization completed")

    print(f"Elapsed Time: {elapsed:.2f} sec")

    # =========================================================================
    # SIZE REPORT
    # =========================================================================

    fp32_size = os.path.getsize(fp32_model) / (1024 * 1024)

    int8_size = os.path.getsize(int8_model) / (1024 * 1024)

    reduction = (
        (fp32_size - int8_size) / fp32_size
    ) * 100

    print("\nMODEL SIZE REPORT")

    print("-" * 40)

    print(f"FP32 Size : {fp32_size:.2f} MB")

    print(f"INT8 Size : {int8_size:.2f} MB")

    print(f"Reduction : {reduction:.2f}%")

    # =========================================================================
    # SANITY CHECK
    # =========================================================================

    print("\nRunning sanity-check inference...")

    sanity_session = ort.InferenceSession(
        str(int8_model),
        providers=["CPUExecutionProvider"]
    )

    sanity_input = sanity_session.get_inputs()[0].name

    for i in range(min(5, len(image_paths))):

        img_path = random.choice(image_paths)

        tensor = preprocess_fn(img_path)

        outputs = sanity_session.run(
            None,
            {sanity_input: tensor}
        )

        print(f"\n[{i + 1}/5] {img_path.name}")

        for idx, out in enumerate(outputs):

            print(
                f"Output {idx}: "
                f"shape={out.shape}, "
                f"dtype={out.dtype}"
            )

    print("\n[OK] Sanity-check completed")

# =============================================================================
# MAIN
# =============================================================================


def main():

    print("\n" + "=" * 80)

    print("ONNX RUNTIME STATIC INT8 QUANTIZATION")

    print("=" * 80)

    # =========================================================================
    # VERIFY MODELS
    # =========================================================================

    if not SCRFD_ONNX.exists():

        raise FileNotFoundError(
            f"Missing SCRFD model: {SCRFD_ONNX}"
        )

    if not ARCFACE_ONNX.exists():

        raise FileNotFoundError(
            f"Missing ArcFace model: {ARCFACE_ONNX}"
        )

    # =========================================================================
    # LOAD DATASETS
    # =========================================================================

    print("\nLoading SCRFD calibration dataset...")

    scrfd_images = collect_images(
        SCRFD_DATASET,
        validate_scrfd_image
    )

    if len(scrfd_images) < MAX_CALIBRATION_SAMPLES:

        raise RuntimeError(
            f"SCRFD calibration dataset too small. "
            f"Found {len(scrfd_images)}, "
            f"expected at least "
            f"{MAX_CALIBRATION_SAMPLES}."
        )

    print("\nLoading ArcFace calibration dataset...")

    arcface_images = collect_images(
        ARCFACE_DATASET,
        validate_arcface_image
    )

    if len(arcface_images) < MAX_CALIBRATION_SAMPLES:

        raise RuntimeError(
            f"ArcFace calibration dataset too small. "
            f"Found {len(arcface_images)}, "
            f"expected at least "
            f"{MAX_CALIBRATION_SAMPLES}."
        )

    # =========================================================================
    # QUANTIZE SCRFD (STATIC INT8)
    # =========================================================================

    run_quantization(
        label="SCRFD-10G",
        fp32_model=SCRFD_ONNX,
        int8_model=SCRFD_INT8,

        image_paths=scrfd_images[
            :MAX_CALIBRATION_SAMPLES
        ],

        preprocess_fn=preprocess_scrfd,

        quantize_type="static",

        quant_format=QuantFormat.QOperator,

        activation_type=QuantType.QUInt8,

        weight_type=QuantType.QInt8,

        per_channel=False,
    )

    # =========================================================================
    # QUANTIZE ARCFACE (DYNAMIC INT8)
    # =========================================================================

    run_quantization(
        label="ArcFace-R50",
        fp32_model=ARCFACE_ONNX,
        int8_model=ARCFACE_INT8,

        image_paths=arcface_images[
            :MAX_CALIBRATION_SAMPLES
        ],

        preprocess_fn=preprocess_arcface,

        quantize_type="dynamic",

        weight_type=QuantType.QInt8,

        per_channel=False,
    )

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================

    print("\n" + "=" * 80)

    print("QUANTIZATION COMPLETED SUCCESSFULLY")

    print("=" * 80)

    print("\nGenerated Models:")

    print(f"[OK] {SCRFD_INT8}")

    print(f"[OK] {ARCFACE_INT8}")

    print("\nNext Steps:")

    print("1. Run FP32 vs INT8 validation")

    print("2. Recalibrate cosine thresholds")

    print("3. Regenerate embedding gallery")

    print("4. Run benchmark.py")

    print("5. Perform soak testing")

# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":

    main()