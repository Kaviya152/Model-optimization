# InsightFace Quantization Note

<div style="background:#e8f5e9;padding:12px;border-left:6px solid #2e7d32">
<b>Scope:</b> This note is only for quantizing <b>InsightFace SCRFD</b> and <b>ArcFace</b>. It does not quantize MQTT listener, Frigate NVR, Qdrant, alert logic, or the full application pipeline.
</div>

---

# Quick Runtime Selection Table

| Deployment scenario | Recommended runtime | Quantization mode | Hardware access | Cross-platform support | Accuracy expectation | CPU speed expectation | Recommendation |
|---|---|---|---|---|---|---|---|
| Intel hardware, advanced CPU optimization | <span style="color:#2e7d32"><b>OpenVINO NNCF</b></span> | INT8 with strict calibration | Very strong access to Intel CPU optimizations such as AVX/VNNI/Deep Learning Boost | Lower than ONNX Runtime; mainly Intel-focused | Good if calibration data is representative and validation passes | <span style="color:#2e7d32"><b>Very fast / often fastest on Intel</b></span> | Best when final deployment machine is Intel CPU |
| Cross-platform CPU / ARM / mixed hardware | <span style="color:#1565c0"><b>ONNX Runtime</b></span> | INT8 first, FP32 fallback if accuracy drops | General CPU access across vendors | <span style="color:#2e7d32"><b>High</b></span>; works across Windows/Linux/Mac, AMD, Intel, ARM | Good; INT8 must be validated, FP32 available as fallback | <span style="color:#ef6c00"><b>Low to moderate speed gain</b></span> compared with FP32; hardware-dependent | Best first choice when hardware is unknown or mixed |

<div style="background:#ede7f6;padding:12px;border-left:6px solid #4527a0">
<b>Simple rule:</b> If the target CPU is definitely Intel, test <b>OpenVINO NNCF INT8</b>. If the deployment hardware is open, mixed, ARM, AMD, or uncertain, start with <b>ONNX Runtime INT8</b> and keep FP32 as fallback.
</div>

---

# 1. What We Are Quantizing

The project uses the InsightFace ecosystem for face analysis.

InsightFace can expose a unified API where one face result may contain:

```json
{
  "bbox": [x1, y1, x2, y2],
  "embedding": [0.01, 0.23, "..."],
  "gender": 1,
  "age": 27,
  "pose": [yaw, pitch, roll]
}
```

But internally these outputs usually come from separate model components.

For this task, we quantize only:

| Model | Purpose | Output used by system |
|---|---|---|
| SCRFD | face detection | `bbox` |
| ArcFace | face recognition | `embedding` |

Out of scope for this quantization note:

| Component | Status |
|---|---|
| MQTT listener | Not a model, no quantization |
| Frigate NVR | External video/NVR system, no quantization here |
| Qdrant | Vector database, no model quantization |
| Gender/age model | Only quantize later if that separate ONNX model is required |
| Landmark/pose model | Only quantize later if that separate ONNX model is required |

---

# 2. Best Quantization Technique

<div style="background:#e3f2fd;padding:12px;border-left:6px solid #1565c0">
<b>Best technique:</b> Static INT8 Post-Training Quantization, also called Static INT8 PTQ.
</div>

This means:

```text
Already-trained InsightFace ONNX model
-> representative calibration images
-> INT8 quantized model
-> CPU inference
```

This is:

- not retraining
- not fine-tuning
- not quantization-aware training
- only deployment/inference optimization

---

# 3. Why Static INT8 PTQ Is Best

SCRFD and ArcFace are vision/CNN-style ONNX models.

For this type of model, the correct first approach is:

```text
Static INT8 quantization with calibration data
```

Reason:

| Technique | Meaning | Use here? |
|---|---|---|
| Dynamic INT8 | Quantizes some values at runtime | Not best first choice for CNN face models |
| Static INT8 PTQ | Uses calibration images before deployment | <span style="color:#2e7d32"><b>Yes, recommended</b></span> |
| QAT | Train model while simulating INT8 | No for v1 |
| Fine-tune then quantize | Train on labeled project data, then quantize | Only later if PTQ fails |

Official ONNX Runtime documentation describes static quantization as using calibration data to compute activation ranges before inference.

OpenVINO NNCF also supports post-training INT8 quantization using representative calibration data.

---

# 4. Calibration Meaning

<div style="background:#fff3e0;padding:12px;border-left:6px solid #ef6c00">
<b>Important:</b> Calibration is not training. Calibration is a required step inside static quantization.
</div>

Calibration does this:

```text
Run sample production-like images through FP32 model
-> collect activation ranges
-> calculate INT8 scale / zero-point values
-> create quantized INT8 model
```

No identity labels are required for calibration.

Recommended calibration data:

| Model | Calibration input |
|---|---|
| SCRFD | 200-1000 real school/CCTV frames |
| ArcFace | 500-2000 aligned face crops, usually 112x112 |

Use images that represent real deployment:

- CCTV angle
- indoor lighting
- side faces
- distance from camera
- partial face if expected
- student/staff enrollment-style faces

---

# 5. Two Valid CPU Deployment Ways

There are two good ways to run INT8 quantized InsightFace models on CPU:

```text
1. ONNX Runtime INT8
2. OpenVINO NNCF INT8
```

Both are inference/deployment-layer optimizations.

---

# 6. ONNX Runtime INT8

## What It Is

ONNX Runtime is a high-performance inference engine for running ONNX models.

It supports CPU, GPU, TensorRT, DirectML, OpenVINO Execution Provider, ARM, and edge devices.

## What INT8 Means Here

```text
Run SCRFD / ArcFace as quantized INT8 ONNX models
using ONNX Runtime CPU
```

instead of:

```text
Run FP32 ONNX models
```

## Workflow

For InsightFace models that are already ONNX:

```text
SCRFD.onnx
ArcFace.onnx
-> static INT8 quantization with calibration data
-> SCRFD_int8.onnx
-> ArcFace_int8.onnx
-> run with ONNX Runtime CPU
```

## Why Use It

| Benefit | Why |
|---|---|
| Portable | Works across Windows/Linux/Mac and different CPUs |
| Easy deployment | ONNX models are simple to package |
| Faster than FP32 | INT8 can reduce CPU compute and memory use |
| Widely supported | ONNX Runtime has strong ecosystem support |

## Example Architecture

```text
Camera / Frigate frame
-> application receives frame
-> SCRFD INT8 ONNX Runtime
-> bbox
-> ArcFace INT8 ONNX Runtime
-> embedding
-> Qdrant cosine similarity
-> known person or stranger
```

Note:

```text
Frigate and MQTT are only frame/event sources.
They are not part of model quantization.
```

---

# 7. OpenVINO NNCF INT8

## What It Is

OpenVINO is Intel's inference optimization framework.

NNCF means:

```text
Neural Network Compression Framework
```

OpenVINO NNCF INT8 means:

```text
Convert / optimize SCRFD and ArcFace for Intel CPU inference
using INT8 quantization
```

## Why It Can Be Faster on Intel

Intel CPUs may support:

- AVX2
- AVX512
- VNNI
- Intel Deep Learning Boost

OpenVINO is highly optimized for Intel CPUs, so on Intel hardware it is often faster than a generic runtime.

| Engine | Typical CPU speed |
|---|---|
| PyTorch FP32 | slow |
| ONNX Runtime INT8 | fast |
| OpenVINO NNCF INT8 | often fastest on Intel |

---

# 8. Which One Is Best?

<div style="background:#ede7f6;padding:12px;border-left:6px solid #4527a0">
<b>Best practical decision:</b> Use <b>ONNX Runtime INT8</b> for generic CPU deployment. Use <b>OpenVINO NNCF INT8</b> if the target hardware is Intel CPU and maximum CPU performance is required.
</div>

| Scenario | Better choice |
|---|---|
| Generic CPU deployment | ONNX Runtime INT8 |
| Mixed machines | ONNX Runtime INT8 |
| AMD CPU | ONNX Runtime INT8 |
| ARM CPU | ONNX Runtime INT8 |
| Intel CPU | OpenVINO NNCF INT8 |
| Maximum Intel performance | OpenVINO NNCF INT8 |

For this project:

```text
If hardware is unknown or mixed:
choose ONNX Runtime INT8 first.

If final deployment machine is Intel CPU:
benchmark OpenVINO NNCF INT8 also.
```

---

# 9. Recommended Step-by-Step Plan

## Step 1 - Baseline FP32

Run current models:

```text
SCRFD FP32
ArcFace FP32
```

Measure:

| Metric | What it means | How to measure on FP32 ONNX |
|---|---|---|
| Accuracy | Overall recognition correctness | Run enrolled/known and stranger test faces, compare predicted identity vs expected identity |
| FAR | False Acceptance Rate: stranger wrongly accepted as known | `false_accepts / total_stranger_attempts` |
| FRR | False Rejection Rate: known person wrongly marked stranger | `false_rejects / total_known_attempts` |
| FPS | Frames processed per second | Process fixed video/frames and calculate `frames / total_seconds` |
| RAM | Memory used by inference process | Measure process memory while SCRFD + ArcFace ONNX are loaded and running |
| SCRFD `bbox` quality | Whether detected face boxes stay reliable | Compare detected boxes, missed faces, and face count against FP32 baseline/manual review |
| ArcFace `embedding` quality | Whether embeddings still separate known vs stranger | Compare cosine score distributions for same-person and different-person pairs |

Baseline table to fill before quantization:

| Metric | FP32 ONNX result |
|---|---|
| Accuracy | TBD |
| FAR | TBD |
| FRR | TBD |
| FPS | TBD |
| RAM | TBD |

## Step 2 - Prepare Calibration Data

```text
SCRFD calibration:
real school/CCTV frames

ArcFace calibration:
aligned face crops
```

No labels are needed for calibration.

## Step 3 - Quantize SCRFD First

```text
SCRFD FP32 ONNX
-> static INT8 PTQ
-> SCRFD INT8 ONNX / OpenVINO INT8
```

Validate:

- face still detected
- bbox is close to FP32
- missed faces do not increase significantly
- CPU latency improves

## Step 4 - How to Do Static INT8 PTQ Using ONNX Runtime

ONNX Runtime provides a Python API called `quantize_static()` for post-training static quantization.

Official behavior:

```text
FP32 ONNX model
-> calibration data reader
-> quantize_static()
-> INT8 ONNX model
```

Recommended ONNX Runtime settings for first trial:

| Setting | Recommended value |
|---|---|
| Quantization method | Static INT8 PTQ |
| Quant format | QDQ |
| Activation/weight type | S8S8 first |
| Calibration method | MinMax first |
| Runtime | CPUExecutionProvider |

ONNX Runtime documentation says S8S8 with QDQ is the default CPU choice that balances performance and accuracy. If accuracy drops heavily, try U8U8 or another calibration method such as Percentile.

Install:

```bash
pip install onnx onnxruntime opencv-python numpy
```

Optional pre-processing:

```bash
python -m onnxruntime.quantization.preprocess \
  --input scrfd_fp32.onnx \
  --output scrfd_preprocessed.onnx
```

Basic static quantization template:

```python
import os
import cv2
import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


class ImageCalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths, input_name, preprocess_fn):
        self.image_paths = image_paths
        self.input_name = input_name
        self.preprocess_fn = preprocess_fn
        self.index = 0

    def get_next(self):
        if self.index >= len(self.image_paths):
            return None

        image_path = self.image_paths[self.index]
        self.index += 1

        image = cv2.imread(image_path)
        input_tensor = self.preprocess_fn(image)

        return {self.input_name: input_tensor}


def preprocess_scrfd(image):
    # Replace size/normalization with the exact preprocessing used by current SCRFD.
    image = cv2.resize(image, (640, 640))
    image = image.astype(np.float32)
    image = image.transpose(2, 0, 1)[None, ...]
    return image


def preprocess_arcface(face_crop):
    # Replace normalization with the exact preprocessing used by current ArcFace.
    face_crop = cv2.resize(face_crop, (112, 112))
    face_crop = face_crop.astype(np.float32)
    face_crop = face_crop.transpose(2, 0, 1)[None, ...]
    return face_crop


def quantize_model(fp32_model, int8_model, calibration_images, input_name, preprocess_fn):
    reader = ImageCalibrationReader(
        image_paths=calibration_images,
        input_name=input_name,
        preprocess_fn=preprocess_fn,
    )

    quantize_static(
        model_input=fp32_model,
        model_output=int8_model,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )


scrfd_images = [os.path.join("calibration/scrfd_frames", f) for f in os.listdir("calibration/scrfd_frames")]
arcface_images = [os.path.join("calibration/arcface_faces", f) for f in os.listdir("calibration/arcface_faces")]

quantize_model(
    fp32_model="scrfd_fp32.onnx",
    int8_model="scrfd_int8.onnx",
    calibration_images=scrfd_images,
    input_name="input.1",
    preprocess_fn=preprocess_scrfd,
)

quantize_model(
    fp32_model="arcface_fp32.onnx",
    int8_model="arcface_int8.onnx",
    calibration_images=arcface_images,
    input_name="input.1",
    preprocess_fn=preprocess_arcface,
)
```

Important:

```text
input_name must match the real ONNX model input name.
preprocess_scrfd() and preprocess_arcface() must match the existing production preprocessing.
```

You can check the input name using:

```python
import onnxruntime as ort

session = ort.InferenceSession("arcface_fp32.onnx", providers=["CPUExecutionProvider"])
print(session.get_inputs()[0].name)
print(session.get_inputs()[0].shape)
```

## Step 5 - Quantize ArcFace Second

```text
ArcFace FP32 ONNX
-> static INT8 PTQ
-> ArcFace INT8 ONNX / OpenVINO INT8
```

Validate:

- embeddings are stable enough
- same-person cosine scores remain high
- different-person cosine scores remain low
- stranger threshold can still separate known/unknown

## Step 6 - Regenerate Qdrant Gallery

If ArcFace is quantized, regenerate enrolled embeddings.

Correct:

```text
ArcFace INT8
-> regenerate all enrolled face embeddings
-> store embeddings as float32 vectors in Qdrant
-> use cosine similarity
```

Avoid:

```text
old FP32 gallery embeddings
+ new INT8 query embeddings
```

unless tested, because INT8 can shift similarity scores.

## Step 7 - Recalibrate Stranger Threshold

After ArcFace quantization, retune:

```text
STRICT_MATCH_THRESHOLD
REVIEW_MIN_SCORE_GAP
```

because INT8 can slightly change embedding values and cosine similarity.

## Step 8 - Compare FP32 ONNX vs INT8 ONNX

Final approval table:

| Metric | FP32 ONNX | INT8 ONNX | Decision |
|---|---|---|---|
| Accuracy | TBD | TBD | Pass/fail |
| FAR | TBD | TBD | Pass/fail |
| FRR | TBD | TBD | Pass/fail |
| FPS | TBD | TBD | Pass/fail |
| RAM | TBD | TBD | Pass/fail |
| SCRFD bbox quality | TBD | TBD | Pass/fail |
| ArcFace similarity separation | TBD | TBD | Pass/fail |

Deploy INT8 only if:

```text
FPS improves
RAM is same or lower
FAR does not increase beyond allowed limit
FRR does not increase beyond allowed limit
bbox detection remains acceptable
known/stranger separation remains acceptable after threshold recalibration
```

---

# 10. Proof Needed Before Approval

INT8 should be approved only if it is faster and accuracy is acceptable.

| Check | FP32 | INT8 | Pass condition |
|---|---|---|---|
| SCRFD detection latency | measure | measure | INT8 faster |
| ArcFace embedding latency | measure | measure | INT8 faster |
| Face bbox quality | baseline | compare | no major drop |
| Known-person similarity | baseline | compare | no major drop |
| Stranger separation | baseline | compare | threshold still works |
| CPU FPS | measure | measure | meets deployment target |
| RAM | measure | measure | same or lower |

<div style="background:#ffebee;padding:12px;border-left:6px solid #c62828">
<b>Do not approve INT8 only because the model runs.</b> Approve it only after bbox quality, embedding similarity, stranger threshold, FPS, and RAM are measured.
</div>

---

# 11. Final Statement to Lead

<div style="background:#e8f5e9;padding:12px;border-left:6px solid #2e7d32">
We only need to quantize the InsightFace face models: <b>SCRFD</b> for face bounding boxes and <b>ArcFace</b> for embeddings. The best first method is <b>Static INT8 Post-Training Quantization</b> using representative school/CCTV calibration data. Use <b>ONNX Runtime INT8</b> for generic CPU deployment. Use <b>OpenVINO NNCF INT8</b> if the final machine is Intel CPU and maximum speed is required. MQTT listener, Frigate NVR, Qdrant, and application logic are not part of model quantization.
</div>

---

# 12. Official References

- ONNX Runtime quantization documentation: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- OpenVINO NNCF basic quantization flow: https://docs.openvino.ai/2024/openvino-workflow/model-optimization-guide/quantizing-models-post-training/basic-quantization-flow.html
- OpenVINO post-training quantization overview: https://docs.openvino.ai/2023.3/ptq_introduction.html
- Qdrant distance metrics / cosine guidance: https://qdrant.tech/course/essentials/day-1/distance-metrics/
