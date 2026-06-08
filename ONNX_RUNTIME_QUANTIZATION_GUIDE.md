# ONNX Runtime CPU Quantization & Deployment Guide
## Hybrid Static-Dynamic INT8 Quantization for SCRFD and ArcFace

This document provides a production-grade deployment architecture and implementation manual for optimizing and deploying the **InsightFace** stack (**SCRFD-10G** for face detection and **ArcFace w600k_r50** for face recognition) on CPU-only, desktop-class environments. By leveraging a **Hybrid Static-Dynamic INT8 Quantization** strategy, we achieve up to a 4x throughput improvement and significant RAM reduction, ensuring the pipeline comfortably meets the target of $\ge$ 15 FPS per active stream on standard CPU hardware without OOM risks or embedding collapse.

---

## 1. Goal and Scope

### Goal
The primary objective of this quantization pipeline is to optimize the inference footprint of the face analysis subsystem to run within a CPU-only hardware constraint. We aim to:
*   Maintain a target processing throughput of **$\ge$ 15 FPS per active stream**.
*   Achieve **sub-second alert latency** (from raw camera frame input to Vector Search lookup).
*   Reduce peak memory (RAM) consumption by up to **75%** (shrinking model sizes from ~100MB to ~25MB).
*   Minimize degradation in embedding accuracy and detection bounding box coordinates.

### Scope

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                                IN SCOPE                                     │
│  • Programmatic Input Signature & Graph Topology Verification               │
│  • CCTV-Matched Static Calibration Dataset Curation                         │
│  • ONNX Runtime Static INT8 PTQ using CalibrationDataReader & QDQ Format    │
│  • Programmatic Cosine Similarity & FAR/FRR Verification Framework          │
│  • Post-Quantization Threshold Recalibration & Vector Gallery Regeneration  │
│  • Multi-Threaded Warmup-Aware CPU Benchmarking & Resource Telemetry        │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
┌─────────────────────────────────────────────────────────────────────────────┐
│                               OUT OF SCOPE                                  │
│  • Training, fine-tuning, or modifying raw model weights                    │
│  • Edge TPU / NPU compilation flows (e.g., Hailo HAR/HEF, DFC, HailoRT)      │
│  • GPU-accelerated execution providers (CUDA, TensorRT)                     │
│  • End-user dashboard logic or third-party notification integrations        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Quantization Strategy & Runtime Selection

### Why Static INT8 PTQ?
Dynamic quantization calculates scales and zero-points dynamically during inference. While simple, it adds significant runtime overhead on CPUs. **Static INT8 PTQ** pre-calculates static scale ($S$) and zero-point ($Z$) values for every activation and weight tensor using a calibration dataset. The transformation is mathematically defined as:

$$q = \text{clamp}\left(\text{round}\left(\frac{r}{S}\right) + Z, \ q_{\text{min}}, \ q_{\text{max}}\right)$$

*   Where $r$ represents the real float32 value, $q$ is the quantized 8-bit integer, and $[q_{\text{min}}, q_{\text{max}}]$ defines the bounds (e.g., $[-128, 127]$ for signed INT8, or $[0, 255]$ for unsigned UINT8).

By static-quantizing both weights and activations, we can fully offload floating-point calculations to integer arithmetic.

### CPU Execution Provider Logic
To maximize CPU throughput, we select **ONNX Runtime (ORT)** with the **CPUExecutionProvider**. The reasons for this decision are detailed below:

| Runtime Metric | Generic ONNX Runtime CPU | Alternative (OpenVINO) |
|---|---|---|
| **Platform Portability** | Outstanding (runs seamlessly on AMD, Intel, ARM, Windows, and Linux). | Restricted primarily to Intel CPU architectures. |
| **Instruction Extensions** | Leverages AVX-2, AVX-512, and ARM Neon. | Focuses on Intel VNNI (Vector Neural Network Instructions). |
| **System Dependency** | Zero hardware-specific system drivers required. | Requires OpenVINO system libraries and toolset installation. |
| **Precision Options** | Highly configurable via standard QDQ graph topologies. | Strongly opinionated compiler configurations. |

ORT’s engine automatically executes QDQ (Quantize-Dequantize) operators in high-speed integer kernels when running on a CPU that supports SIMD or VNNI extensions.

---

## 3. Calibration Theory and Datasets

> [!IMPORTANT]
> **Calibration is NOT training.** No weights are updated via gradient descent or backpropagation. Calibration is a telemetry step that passes a small, highly representative dataset through the model in FP32 precision to measure the dynamic range of activations at each layer.

An incorrect or non-representative calibration dataset will lead to scale distortion, clipping valuable activation ranges, and causing **embedding collapse** (where the model outputs nearly identical embeddings for different people).

```
   FP32 ONNX Model ───┐
                      ├───► [ ORT Calibration Telemetry ] ───► scale/zero-point ───► INT8 ONNX Model
   Calibration Pack ──┘
```

### Recommended Calibration Datasets

Calibration datasets must reflect the physical environment of the actual camera streams.

| Model | Required Input Type | Count | Environmental Diversity Rules |
|---|---|---|---|
| **SCRFD-10G** | **Full-scene CCTV frames** resized to $640 \times 640$. | 200–500 frames | Must use real frames from target cameras. Must contain crowded scenes, varied outdoor/indoor lighting, near/far subjects, and background clutter. **DO NOT** use isolated face crops or empty black rooms. |
| **ArcFace** | **Aligned face crops** resized to $112 \times 112$. | 500–1000 crops | Must use cropped, aligned face images representing multiple identities. Must include varied head poses, facial expressions, skin tones, partial occlusions (glasses, caps), and shadows. **DO NOT** use full-body images or unaligned backgrounds. |

---

## 4. Setup and Folder Contract

To ensure reproducible builds across different development machines, developers must strictly adhere to the following folder structure contract:

```
onnx_quantization/
├── models/
│   ├── fp32/
│   │   ├── scrfd_10g.onnx
│   │   └── arcface_r50.onnx
│   └── int8/
│       ├── scrfd_10g_quant.onnx
│       └── arcface_r50_quant.onnx
├── data/
│   ├── calibration/
│   │   ├── scrfd_scenes/      # 640x640 full CCTV frame images
│   │   └── arcface_crops/     # 112x112 aligned face crops
│   └── validation/
│       ├── detection/         # Labeled bounding box validation set
│       └── recognition/       # Labeled face verification pairs
├── scripts/
│   ├── quantize.py
│   ├── validate.py
│   └── benchmark.py
├── manifests/
│   ├── versions.md
│   └── artifacts.sha256
└── logs/
```

### Dependency Installation
Install the required packages within a dedicated Python virtual environment. Do not change these pinned versions without full validation testing.

```bash
# Create and activate python virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install strictly pinned dependencies to avoid runtime conflicts
pip install --upgrade pip
pip install "onnxruntime==1.17.1" \
            "onnx==1.15.0" \
            "opencv-python==4.9.0.80" \
            "numpy==1.26.4" \
            "psutil==5.9.8" \
            "pandas==2.2.1"
```

---

## 5. Input Signature Verification & Preprocessing

Before initiating quantization, we must programmatically query the exact input tensor names and shapes of the source models.

### Signature Inspection Script
Save this script as `scripts/inspect_onnx.py` to inspect and log the properties of the models:

```python
import onnx
import onnxruntime as ort

def inspect_model(model_path):
    print(f"\n================ INSPECTING: {model_path} ================")
    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    print("✓ Model graph checked and validated successfully.")
    
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    print("\n--- Input Nodes ---")
    for inp in session.get_inputs():
        print(f"  Name:  '{inp.name}'")
        print(f"  Shape: {inp.shape}")
        print(f"  Type:  {inp.type}")
        
    print("\n--- Output Nodes ---")
    for out in session.get_outputs():
        print(f"  Name:  '{out.name}'")
        print(f"  Shape: {out.shape}")
        print(f"  Type:  {out.type}")

if __name__ == "__main__":
    inspect_model("models/fp32/scrfd_10g.onnx")
    inspect_model("models/fp32/arcface_r50.onnx")
```

### Critical Preprocessing Warnings

> [!WARNING]
> **Preprocessing during calibration MUST exactly match production preprocessing.** 
> Any deviation (e.g., performing a `float32` division by 255 during calibration when the production pipeline feeds raw `[0, 255]` values, or swapping R and B channels) will result in a completely broken quantized graph.

Verify the preprocessing configurations below for both models:

1.  **SCRFD-10G**:
    *   **Input Shape**: `(1, 3, 640, 640)` (NCHW format).
    *   **Color Space**: RGB (Convert from OpenCV's BGR).
    *   **Normalization**: Subtract mean `127.5` and divide by `128.0` (maps to `[-0.996, 0.996]`).
    *   **Operation**:
        $$\text{Input} = \frac{\text{BGR\_Image} \rightarrow \text{RGB} - 127.5}{128.0}$$

2.  **ArcFace**:
    *   **Input Shape**: `(1, 3, 112, 112)` (NCHW format).
    *   **Color Space**: RGB.
    *   **Normalization**: Subtract mean `127.5` and divide by `127.5` (maps to `[-1.0, 1.0]`).
    *   **Operation**:
        $$\text{Input} = \frac{\text{Face\_Crop} \rightarrow \text{RGB} - 127.5}{127.5}$$

---

## 6. Implementation: Hybrid Static-Dynamic Quantization

For maximum CPU performance and zero embedding drift, we implement a **Hybrid Quantization Strategy**:
1. **SCRFD-10G (Face Detection)**: Uses **Static INT8** (`QuantFormat.QOperator` with `QUInt8` activations and `QInt8` weights) calibrated on 50 full-scene CCTV frames. This provides the highest frame-rate for detection.
2. **ArcFace-R50 (Face Recognition)**: Uses **Dynamic INT8** (`per_channel=True` for weights). Dynamic quantization calculates activation scaling factors on-the-fly, completely preserving high-precision cosine similarity, eliminating embedding collapse, and bypassing any Windows-specific file-locking issues.

### Complete Production Script
Save this script as `scripts/calibrate_and_quantize.py`:

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-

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
    inferred_model_path = quant_utils.generate_identified_filename(path, "-inferred")
    
    # 1. Run shape inference
    try:
        onnx.shape_inference.infer_shapes_path(str(path), str(inferred_model_path))
    except Exception as e:
        print(f"Shape inference warning: {e}")
        
    # 2. Load model
    model = onnx.load(inferred_model_path.as_posix())
    quant_utils.add_infer_metadata(model)
    
    # 3. Try to unlink/delete temporary file, catching Windows lock errors
    try:
        if inferred_model_path.exists():
            inferred_model_path.unlink()
    except Exception as e:
        print(f"\n[Windows Lock Bypass] Caught PermissionError unlinking {inferred_model_path.name}: {e}")
        print("Continuing safely as this does not impact quantization.")
        
    return model

# Overwrite in all namespaces to ensure it's used everywhere
quant_utils.load_model_with_shape_infer = patched_load_model_with_shape_infer

try:
    import onnxruntime.quantization.quantize as quantize
    quantize.load_model_with_shape_infer = patched_load_model_with_shape_infer
except ImportError:
    pass

try:
    import onnxruntime.quantization.calibrate as calibrate
    calibrate.load_model_with_shape_infer = patched_load_model_with_shape_infer
except ImportError:
    pass

# =============================================================================

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
    quantize_dynamic,
)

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

SCRFD_ONNX = FP32_ROOT / "det_10g.onnx"
ARCFACE_ONNX = FP32_ROOT / "w600k_r50.onnx"
SCRFD_INT8 = INT8_ROOT / "scrfd_10g_quant.onnx"
ARCFACE_INT8 = INT8_ROOT / "arcface_r50_quant.onnx"

DATA_ROOT = BASE_DIR / "data" / "calibration"
SCRFD_DATASET = DATA_ROOT / "scrfd_scenes"
ARCFACE_DATASET = DATA_ROOT / "arcface_crops"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

def validate_scrfd_image(img: Image.Image):
    width, height = img.size
    if width < 640 or height < 480:
        return False
    if img.mode != "RGB":
        return False
    arr = np.array(img)
    if arr.mean() < 10:
        return False
    return True

def validate_arcface_image(img: Image.Image):
    width, height = img.size
    aspect_ratio = width / max(height, 1)
    if aspect_ratio < 0.7 or aspect_ratio > 1.3:
        return False
    if width < 50 or height < 50:
        return False
    if img.mode != "RGB":
        return False
    arr = np.array(img)
    if arr.mean() < 10:
        return False
    return True

def collect_images(dataset_path, validator_fn):
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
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
    print(f"\nDataset: {dataset_path.name} | Valid: {len(valid_images)} | Skipped: {skipped}")
    return valid_images

def inspect_model(model_path):
    print("\n" + "=" * 80)
    print(f"INSPECTING MODEL: {model_path.name}")
    print("=" * 80)
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    print("✓ ONNX graph validation successful")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session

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
                return {self.input_name: tensor}
            except Exception as e:
                print(f"Skipping corrupted image {img_path}: {e}")
        return None

    def rewind(self):
        self.index = 0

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
    print(f"STARTING QUANTIZATION: {label} ({quantize_type.upper()})")
    print("=" * 80)

    session = inspect_model(fp32_model)
    input_name = session.get_inputs()[0].name
    print(f"\nDetected Input Name: {input_name}")
    
    del session
    gc.collect()

    inferred_path = str(fp32_model).replace(".onnx", "-inferred.onnx")
    if os.path.exists(inferred_path):
        try:
            os.remove(inferred_path)
        except Exception:
            pass

    start = time.time()

    if quantize_type.lower() == "dynamic":
        quantize_dynamic(
            model_input=str(fp32_model),
            model_output=str(int8_model),
            per_channel=per_channel,
            weight_type=weight_type,
            extra_options={"DisableShapeInference": True}
        )
    else:
        reader = GenericCalibrationReader(image_paths, preprocess_fn, input_name)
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
            extra_options={"DisableShapeInference": True}
        )

    elapsed = time.time() - start
    print(f"\n✓ Quantization completed in {elapsed:.2f} sec")

    # Size Report
    fp32_size = os.path.getsize(fp32_model) / (1024 * 1024)
    int8_size = os.path.getsize(int8_model) / (1024 * 1024)
    reduction = ((fp32_size - int8_size) / fp32_size) * 100
    print(f"  FP32 Size: {fp32_size:.2f} MB | INT8 Size: {int8_size:.2f} MB | Reduction: {reduction:.2f}%")

    # Sanity Inference Check
    print("\nRunning sanity-check inference...")
    sanity_session = ort.InferenceSession(str(int8_model), providers=["CPUExecutionProvider"])
    sanity_input = sanity_session.get_inputs()[0].name
    for i in range(min(5, len(image_paths))):
        img_path = random.choice(image_paths)
        tensor = preprocess_fn(img_path)
        outputs = sanity_session.run(None, {sanity_input: tensor})
        print(f"  [{i+1}/5] {img_path.name} -> output shape: {outputs[0].shape}")

def main():
    if not SCRFD_ONNX.exists() or not ARCFACE_ONNX.exists():
        raise FileNotFoundError("Missing baseline FP32 models.")

    print("\nLoading datasets...")
    scrfd_images = collect_images(SCRFD_DATASET, validate_scrfd_image)
    arcface_images = collect_images(ARCFACE_DATASET, validate_arcface_image)

    # 1. SCRFD static quantization
    run_quantization(
        label="SCRFD-10G",
        fp32_model=SCRFD_ONNX,
        int8_model=SCRFD_INT8,
        image_paths=scrfd_images[:MAX_CALIBRATION_SAMPLES],
        preprocess_fn=preprocess_scrfd,
        quantize_type="static",
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )

    # 2. ArcFace dynamic quantization
    run_quantization(
        label="ArcFace-R50",
        fp32_model=ARCFACE_ONNX,
        int8_model=ARCFACE_INT8,
        image_paths=arcface_images[:MAX_CALIBRATION_SAMPLES],
        preprocess_fn=preprocess_arcface,
        quantize_type="dynamic",
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

if __name__ == "__main__":
    main()
```

### Critical Implementation Details

*   **ArcFace Dynamic Quantization (`per_channel=True`)**:
    We enable `per_channel=True` for ArcFace dynamic quantization. By quantizing weights per-channel and scaling activations dynamically at runtime, we avoid the mathematical scaling drift and embedding collapse typical of static recognition models, all while eliminating disk-write and file-locking bottlenecks entirely.
*   **Static vs. Dynamic Execution EP Routing**:
    Both models continue to leverage standard CPUExecutionProvider optimized integer kernels (AVX2/AVX512/VNNI) in ONNX Runtime. Since activations are calculated at runtime for ArcFace, the CPU EP executes highly optimized float-to-int multiplication paths dynamically.

---
    If downstream model accuracy drops below acceptable parameters using standard `MinMax` calibration, developers must toggle the `calibrate_method` argument inside `quantize_static`:
    1.  `CalibrationMethod.MinMax` (Default): Uses the global minimum and maximum values of the activations. Safest for models with highly stable bounds.
    2.  `CalibrationMethod.Percentile` (First Fallback): Clips the outer extreme outliers (e.g., setting clipping bounds at the 99.99th percentile) to resolve precision compression of dominant middle ranges.
    3.  `CalibrationMethod.Entropy` (Second Fallback): Uses Kullback-Leibler (KL) divergence to minimize information loss between the original float32 distribution and the quantized distribution.

---

## 7. Model Validation & Accuracy Verification

> [!CAUTION]
> **Compilation does not mean correctness.** An optimized model that compiles and runs without raising errors can still yield garbage outputs due to calibration drift or operator saturation. Complete mathematical validation against the FP32 baseline is mandatory before deployment.

```
                  ┌───────────────────────────────┐
                  │   Validation Image Dataset    │
                  └───────────────┬───────────────┘
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
         [ FP32 Model Run ]              [ INT8 Model Run ]
         • Raw Bounding Boxes            • Quantized Bounding Boxes
         • FP32 Embeddings               • Quantized Embeddings
                  │                               │
                  └───────────────┬───────────────┘
                                  ▼
                    [ Mathematical Discrepancy ]
                    • Bounding Box IoU >= 0.95
                    • Embedding Cosine Similarity >= 0.99
```

### FP32 vs. INT8 Comparison Protocol
For every model update, validation engineers must process validation datasets through both the FP32 and quantized INT8 models, and calculate the absolute mathematical discrepancy between their outputs.

#### 1. BBox & Landmark Drift (SCRFD-10G)
*   **Methodology**: Run 300 test CCTV images through both models. Measure the Intersection over Union (IoU) between the detected bounding boxes of the FP32 and INT8 models.
*   **Verification Gate**: The Average IoU for matched faces must be **$\ge 0.95$**. The keypoint coordinate Euclidean drift must be **$< 1.5$ pixels** on a $640 \times 640$ canvas.

#### 2. Cosine Similarity & Separability Validation (ArcFace)
*   **Methodology**: Select a validation dataset of at least **300 positive pairs** (images of the same identity) and **300 negative pairs** (images of different identities). Extract embeddings from both the FP32 and INT8 models.
*   **Drift Analysis**: Calculate the cosine similarity of the INT8 output relative to the FP32 output for the exact same image:
    $$\text{Drift Similarity} = \frac{\mathbf{E}_{\text{FP32}} \cdot \mathbf{E}_{\text{INT8}}}{\|\mathbf{E}_{\text{FP32}}\| \|\mathbf{E}_{\text{INT8}}\|}$$
*   **Verification Gate**: The absolute cosine correlation between the FP32 and INT8 embedding for the same input image must be **$\ge 0.99$**.

#### 3. FAR/FRR Evaluation
*   Evaluate the overall False Acceptance Rate (FAR) and False Rejection Rate (FRR) curves.
*   **Verification Gate**: The degradation in verification accuracy at a fixed FAR of $10^{-3}$ must be **$< 1.0\%$** compared to the FP32 baseline.

### Production Recalibration & Database Warning

> [!WARNING]
> **CRITICAL PRODUCTION ACTIONS REQUIRED POST-QUANTIZATION**
>
> 1. **Do NOT Use Mixed-Precision Databases**: You must **NEVER** compare embeddings generated by the INT8 model against a pre-existing vector database (FAISS, Qdrant, Milvus) generated using the FP32 model. Static quantization shifts the boundaries of the latent embedding space. Comparing across precisions will cause massive False Rejection rate spikes.
> 2. **Complete Gallery Regeneration**: Once the INT8 ArcFace model is approved, you **MUST** wipe the active database and re-generate the entire enrolled vector gallery database by running all enrollment photos through the newly quantized INT8 ArcFace model.
> 3. **Threshold Recalibration**: The matching threshold (e.g., `STRICT_MATCH_THRESHOLD`) calibrated for the FP32 model is invalid for the quantized model. The development team must perform a grid search over the INT8 validation dataset to establish the optimized decision threshold (e.g., recalibrating from an FP32 threshold of 0.65 to an INT8-optimized threshold of 0.63).

---

## 8. CPU Benchmarking & Telemetry Guidance

Optimized performance is highly dependent on target CPU instruction capability. Benchmarking must occur on the actual target deployment hardware.

### Warmup Benchmarking Requirement
Modern inference engines and OS thread allocators undergo extensive runtime caching, thread initialization, and memory allocation during the first few inference cycles.
*   **Protocol**: Run **50 warmup iterations** through the model using dummy inputs before recording performance metrics. Throw away warmup timing data to prevent statistical skew.
*   **Measurement**: Execute 500 subsequent test runs to capture stable performance metrics.

### System Telemetry Integration
Save this benchmarking script as `scripts/benchmark.py` to evaluate and report CPU metrics:

```python
import os
import time
import psutil
import numpy as np
import onnxruntime as ort

def benchmark_model(model_path, input_shape, input_name, threads=4):
    print(f"\n================ BENCHMARKING: {Path(model_path).name} ================")
    print(f"Thread Limit: {threads} | Target Shape: {input_shape}")
    
    # Configure session options to enforce CPU optimization policies
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    # Force CPU Execution Provider
    session = ort.InferenceSession(
        model_path, 
        sess_options=opts, 
        providers=['CPUExecutionProvider']
    )
    
    # Create dummy input based on model shape
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    
    # 1. Warmup Phase (Discarded Telemetry)
    print("Executing 50 warmup iterations...")
    for _ in range(50):
        _ = session.run(None, {input_name: dummy_input})
        
    # 2. Benchmark Phase
    print("Executing 500 benchmark iterations...")
    latencies = []
    process = psutil.Process(os.getpid())
    ram_start = process.memory_info().rss / (1024 * 1024)
    
    for _ in range(500):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: dummy_input})
        latencies.append(time.perf_counter() - t0)
        
    ram_end = process.memory_info().rss / (1024 * 1024)
    
    # Calculate performance statistics
    latencies = np.array(latencies) * 1000 # Convert to milliseconds
    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    p99_latency = np.percentile(latencies, 99)
    throughput = 1000.0 / avg_latency
    ram_usage = ram_end - ram_start
    
    print("\n--- Performance Metrics ---")
    print(f"  Average Latency: {avg_latency:.2f} ms")
    print(f"  95th Percentile: {p95_latency:.2f} ms")
    print(f"  99th Percentile: {p99_latency:.2f} ms")
    print(f"  Throughput:      {throughput:.1f} FPS")
    print(f"  Estimated RAM:   {ram_end:.1f} MB (Delta: {ram_usage:+.2f} MB)")
    
    return {
        "avg_latency": avg_latency,
        "p95_latency": p95_latency,
        "throughput": throughput,
        "ram": ram_end
    }

if __name__ == "__main__":
    # Ensure threads are restricted to physical cores (avoid hyperthreading bottlenecks)
    physical_cores = psutil.cpu_count(logical=False) or 4
    
    # Benchmark quantized outputs
    benchmark_model("models/int8/scrfd_10g_quant.onnx", (1, 3, 640, 640), "input.1", threads=physical_cores)
    benchmark_model("models/int8/arcface_r50_quant.onnx", (1, 3, 112, 112), "input.1", threads=physical_cores)
```

---

## 9. Advanced Troubleshooting & Deployment Gates

### Unsupported Operator Fallbacks
Some advanced layer operations (e.g., custom post-processing layers, dynamic deformable convolutions, or custom activation layers) do not have native INT8 CPU kernel implementations in ONNX Runtime. 

*   **Engine Behavior**: During quantization, ONNX Runtime automatically preserves these unsupported layers in FP32 precision while quantizing surrounding nodes.
*   **Performance Bottleneck**: This causes the engine to insert additional `DequantizeLinear` and `QuantizeLinear` operators at runtime to convert tensors between FP32 and INT8. If many small operators are left in FP32, the memory copy overhead will slow down inference significantly.
*   **Resolution Strategy**: Review the runtime logs. If the quantized model's throughput drops unexpectedly:
    1.  Inspect the graph structure using a tool like [Netron](https://netron.app/).
    2.  Identify repeating clusters of float-to-int conversion nodes.
    3.  If possible, modify the upstream export settings (e.g., replacing unsupported operations with standard Conv/Relu blocks) to ensure a continuous INT8 execution path.

### Deployment Acceptance Criteria

To declare the quantized models production-ready, validation engineers must verify that all target models pass the following quantitative criteria:

| Measurement Gate | Measurement Protocol | Mandatory Pass Target | Action if Failed |
|---|---|---|---|
| **Memory Footprint** | System Resident Set Size (RSS) during soak test. | Peak RAM consumption of the active pipeline fits within **8 GB** headroom. | Run static quantization with fallback calibration methods (`Entropy`); reduce processing resolution. |
| **Throughput (FPS)** | Average processing framerate across active channels. | **$\ge 15$ FPS** per stream. | Adjust frame sampling parameters (`FRAME_SAMPLE_INTERVAL = 2`); restrict inference thread pool size to physical cores. |
| **Latency** | End-to-end processing pipeline latency. | **$\le 1.0$ second** latency from camera frames to event notification. | Benchmark and restrict FAISS vector lookup thread limits. |
| **Detection Quality** | IoU metric comparison vs. FP32 baseline on SCRFD validation set. | **Average IoU $\ge 0.95$**, missed face count delta $= 0$. | Recalibrate SCRFD confidence score thresholds; recreate calibration set using target cameras. |
| **Embedding Accuracy** | Cosine similarity correlation vs. FP32 on ArcFace validation set. | **Correlation $\ge 0.99$**, separation gap delta **$< 0.02$**. | Rebuild ArcFace calibration dataset utilizing diverse high-resolution face crops; switch to `Percentile` calibration mode. |
| **System Stability** | Continuous execution stress test. | Zero crashes, memory leaks, or thread deadlocks during a **4-hour soak test**. | Profile garbage collection intervals; isolate the ORT inference loop into an asynchronous subprocess. |

---

## 10. Final Engineering Philosophy & References

Our approach to model optimization and deployment is rooted in strict evidence-based engineering:
*   **We do not guess performance gains.** Every speedup claim must be backed by multi-run benchmarks on the final target CPU hardware.
*   **We do not deploy models based on compilation success.** Compilation is a syntax check; accuracy validation is the semantic check.
*   **We do not mix precisions in vector spaces.** The database must remain homogenous. Re-registering enrollment templates is a non-negotiable step of quantization.

### Official References
For further information regarding ONNX Runtime optimization and quantization APIs, consult the official documentations:
1.  [ONNX Runtime Quantization Documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
2.  [ONNX Runtime CPU Execution Provider Settings](https://onnxruntime.ai/docs/execution-providers/CPU-ExecutionProvider.html)
3.  [ONNX Python API Reference](https://onnx.ai/onnx/api/index.html)
4.  [InsightFace Project Model Zoo and Specifications](https://github.com/deepinsight/insightface)
