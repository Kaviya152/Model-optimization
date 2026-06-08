# Hailo-8 Model Quantization Guide
## SCRFD · ArcFace · OSNet → HEF for Raspberry Pi 5

---

## Overview

The Hailo-8 NPU on the Raspberry Pi 5 only runs **INT8 integer math** in **HEF format**.  
All models trained in PyTorch/ONNX (float32) must be converted using the **Hailo Dataflow Compiler (DFC)**.

```
ONNX (float32)
    │
    ▼  Step 1: Parse
   HAR  (Hailo Archive — float32, Hailo format)
    │
    ▼  Step 2: Optimize  ← GPU REQUIRED
   HAR  (quantized — INT8, calibrated)
    │
    ▼  Step 3: Compile
   HEF  (runs on Hailo-8 chip)
```

**Where each step runs:**

| Step | Device | Why |
|------|--------|-----|
| Build calibration data | GPU machine (CPU task) | Just image resizing |
| Parse | GPU machine | DFC is x86 Linux only |
| Optimize | GPU machine | **Needs CUDA + cuDNN for level 2+ optimization** |
| Compile | GPU machine | DFC is x86 Linux only |
| Inference | Raspberry Pi 5 | Has Hailo-8 M.2 PCIe chip |

---

## Machine Setup (GPU Machine)

**Machine:** `francis@testaigatewayapp01gpu` (SSH: `10.100.21.85 -p 8429`)  
**Working directory:** `/opt/datagold/model-optimisation`  
**Python env:** `/opt/datagold/model-optimisation/venv` (Python 3.10.13)

### Directory Structure

```
/opt/datagold/model-optimisation/
├── venv/                          # Python virtual environment
├── hailo/
│   └── hailo_dataflow_compiler-3.33.1-py3-none*.whl
├── hailo_model_zoo/               # Contains ALLS scripts and YAML configs
│   └── hailo_model_zoo/cfg/
│       ├── alls/generic/
│       │   ├── scrfd_10g.alls
│       │   ├── arcface_r50.alls
│       │   └── osnet_x1_0.alls   # fixed version: osnet_x1_0_fixed.alls
│       └── networks/
│           ├── scrfd_10g_bnkps.yaml
│           ├── arcface_r50.yaml
│           └── osnet_x1_0.yaml
├── onnx/
│   ├── scrfd_10g_bnkps.onnx
│   ├── arcface_r50.onnx
│   └── osnet_x1_0.onnx
├── image_dataset/
│   ├── scrfd_data/scrfd/          # 4489 full scene images
│   ├── arcface_data/images/       # 4783 face crop images
│   └── market1501/                # Auto-downloaded for OSNet
├── calib/
│   ├── scrfd_calib.npy            # (4489, 640, 640, 3) float32
│   ├── arcface_calib.npy          # (4783, 112, 112, 3) float32
│   └── osnet_calib.npy            # (1024, 256, 128, 3) float32
├── har/
│   ├── scrfd_10g_bnkps.har
│   ├── scrfd_10g_bnkps_quant.har
│   ├── arcface_r50.har
│   ├── arcface_r50_quant.har
│   ├── osnet_x1_0.har
│   └── osnet_x1_0_quant.har
├── hef/
│   ├── scrfd_10g_bnkps.hef
│   ├── arcface_r50.hef
│   └── osnet_x1_0.hef
├── logs/
├── build_calib.py
├── build_osnet_calib.py
└── osnet_x1_0_fixed.alls
```

### System Requirements Check

```bash
# Must have all of these before starting
nvcc --version                                          # CUDA 12.5+
ldconfig -p | grep cudnn                               # cuDNN 9+
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"  # GPU:0
hailo --version                                        # DFC 3.33.1
```

**Critical:** DFC requires cuDNN 9 for optimization level 2+. Without it, optimization falls back to level 0 → embedding collapse in ArcFace/OSNet.

### Install cuDNN if Missing

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
apt-get update
apt-get install -y cuda-toolkit-12-5 libcudnn9-cuda-12 libcudnn9-dev-cuda-12
echo 'export PATH=/usr/local/cuda-12.5/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc && ldconfig
```

### DFC Pinned Dependencies (NEVER change these)

```bash
pip install "numpy==1.26.4" "scipy==1.12.0" "pydantic==2.0.2" \
            "pydantic-core==2.1.2" "annotated-types==0.4.0" \
            "networkx==2.8.8" "typing-extensions==4.12.2"
```

> **Warning:** Installing any other package (e.g. insightface, torch) may break these pins.  
> Always re-run the above after any `pip install`.

---

## Model Specifications

| Model | Task | Input Shape | Output | Input Name | End Nodes |
|-------|------|------------|--------|-----------|-----------|
| SCRFD-10G | Face detection | `(1,3,640,640)` NCHW | 9 tensors (bbox/score/kps × 3 scales) | `input.1` | `Mul_113 Conv_111 Conv_114 Mul_139 Conv_137 Conv_140 Mul_165 Conv_163 Conv_166` |
| ArcFace-R50 | Face recognition | `(1,3,112,112)` NCHW | `(1,512)` embedding | `input.1` | None (full model) |
| OSNet-x1.0 | Person ReID | `(1,3,256,128)` NCHW | `(1,512)` embedding | `images` | None (full model) |

### ALLS Normalization (What Each Model Expects at Runtime)

| Model | Normalization in ALLS | What You Feed at Runtime |
|-------|----------------------|--------------------------|
| SCRFD | `(x - 127.5) / 128.0` | Raw uint8 [0–255] RGB |
| ArcFace | `(x - 127.5) / 127.5` | Raw uint8 [0–255] RGB |
| OSNet | `(x - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]` | Raw uint8 [0–255] RGB |

> **Rule:** Always feed raw [0–255] to all models. The ALLS script normalizes internally inside the chip.  
> **Never** pre-normalize before feeding to Hailo — it will double-normalize and produce garbage output.

---

## Step 1 — Build Calibration Data

Calibration data teaches DFC the real-world pixel value distribution so INT8 quantization is accurate.

### Rules for Calibration Images

| Model | Image Type Required | Wrong Image Type |
|-------|-------------------|-----------------|
| SCRFD | Full scene with faces (640×640) | Face crops, empty scenes |
| ArcFace | Face crops only (112×112) | Full scenes, body shots |
| OSNet | Person body crops (256×128) | Face crops, full scenes |

### SCRFD + ArcFace Calibration Script

```python
# build_calib.py
import os, cv2, numpy as np
from pathlib import Path

SCRFD_DIR   = "image_dataset/scrfd_data/scrfd"
ARCFACE_DIR = "image_dataset/arcface_data/images"
os.makedirs("calib", exist_ok=True)

def load_paths(folder):
    paths = [p for p in sorted(Path(folder).glob("*"))
             if p.suffix.lower() in {".jpg",".jpeg",".png"}]
    np.random.seed(42); np.random.shuffle(paths)
    return paths

# SCRFD — full scene images resized to 640×640
paths = load_paths(SCRFD_DIR)
mm = np.lib.format.open_memmap("calib/scrfd_calib.npy", mode='w+',
                                dtype=np.float32, shape=(len(paths), 640, 640, 3))
for i, p in enumerate(paths):
    img = cv2.imread(str(p))
    if img is None: continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mm[i] = cv2.resize(img, (640, 640)).astype(np.float32)  # raw [0-255]
    if (i+1) % 200 == 0: mm.flush()
mm.flush(); del mm

# ArcFace — face crop images resized to 112×112 (center crop if full photo)
paths = load_paths(ARCFACE_DIR)
mm = np.lib.format.open_memmap("calib/arcface_calib.npy", mode='w+',
                                dtype=np.float32, shape=(len(paths), 112, 112, 3))
for i, p in enumerate(paths):
    img = cv2.imread(str(p))
    if img is None: continue
    h, w = img.shape[:2]; m = min(h, w)
    crop = img[(h-m)//2:(h-m)//2+m, (w-m)//2:(w-m)//2+m]
    mm[i] = cv2.cvtColor(cv2.resize(crop,(112,112)), cv2.COLOR_BGR2RGB).astype(np.float32)
    if (i+1) % 500 == 0: mm.flush()
mm.flush(); del mm
```

### OSNet Calibration Script (Auto-downloads Market-1501)

```python
# build_osnet_calib.py — uses Market-1501 (same dataset OSNet was trained on)
import os, cv2, numpy as np, zipfile, urllib.request
from pathlib import Path

os.makedirs("calib", exist_ok=True)
os.makedirs("image_dataset/market1501", exist_ok=True)

market_dir = "image_dataset/market1501/Market-1501-v15.09.15"
if not os.path.exists(market_dir):
    url = "https://drive.usercontent.google.com/download?id=0B8-rUzbwVRk0c054eEozWG9COHM&export=download&confirm=t"
    urllib.request.urlretrieve(url, "image_dataset/market1501/market.zip")
    with zipfile.ZipFile("image_dataset/market1501/market.zip", 'r') as z:
        z.extractall("image_dataset/market1501")

bbox_train = Path(market_dir) / "bounding_box_train"
paths = [p for p in sorted(bbox_train.glob("*.jpg")) if not p.name.startswith("-1")]
np.random.seed(42); np.random.shuffle(paths)
paths = paths[:1024]

out = np.zeros((1024, 256, 128, 3), dtype=np.float32)
for i, p in enumerate(paths):
    img = cv2.imread(str(p))
    if img is None: continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out[i] = cv2.resize(img, (128, 256)).astype(np.float32)  # W=128, H=256 — raw [0-255]
np.save("calib/osnet_calib.npy", out)
```

### Run Calibration

```bash
# Always run as root with venv activated
sudo su
source /opt/datagold/model-optimisation/venv/bin/activate
cd /opt/datagold/model-optimisation

# Check disk space first — need 25GB free for SCRFD calib
df -h /opt

python build_calib.py
python build_osnet_calib.py
```

### Verify Output

```bash
python -c "
import numpy as np
s = np.load('calib/scrfd_calib.npy', mmap_mode='r')
a = np.load('calib/arcface_calib.npy', mmap_mode='r')
o = np.load('calib/osnet_calib.npy', mmap_mode='r')
print('SCRFD  :', s.shape, s.dtype, s.min(), s.max())   # (N,640,640,3) float32 0.0 255.0
print('ArcFace:', a.shape, a.dtype, a.min(), a.max())   # (N,112,112,3) float32 0.0 255.0
print('OSNet  :', o.shape, o.dtype, o.min(), o.max())   # (1024,256,128,3) float32 0.0 255.0
"
```

**Expected:** All values in range [0.0, 255.0], dtype float32. If you see [-1, 1] or [0, 1] → wrong normalization → redo calibration.

---

## Step 2 — Parse (ONNX → HAR)

Translates ONNX format into Hailo's internal HAR format. No accuracy change.

```bash
mkdir -p har hef logs

# SCRFD — specify end nodes to cut model BEFORE NMS post-processing
hailo parser onnx onnx/scrfd_10g_bnkps.onnx \
  --hw-arch hailo8 \
  --tensor-shapes input.1=[1,3,640,640] \
  --end-node-names Mul_113 Conv_111 Conv_114 Mul_139 Conv_137 Conv_140 Mul_165 Conv_163 Conv_166 \
  --har-path har/scrfd_10g_bnkps.har \
  2>&1 | tee logs/scrfd_parse.log

# ArcFace — no end nodes needed (full model)
hailo parser onnx onnx/arcface_r50.onnx \
  --hw-arch hailo8 \
  --tensor-shapes input.1=[1,3,112,112] \
  --har-path har/arcface_r50.har \
  2>&1 | tee logs/arcface_parse.log

# OSNet — input name is 'images' not 'input.1' (check with: python -c "import onnx; m=onnx.load('onnx/osnet_x1_0.onnx'); print(m.graph.input[0].name)")
hailo parser onnx onnx/osnet_x1_0.onnx \
  --hw-arch hailo8 \
  --tensor-shapes images=[1,3,256,128] \
  --har-path har/osnet_x1_0.har \
  2>&1 | tee logs/osnet_parse.log
```

### How to Find the Correct Input Name

```bash
python -c "
import onnx
m = onnx.load('onnx/YOUR_MODEL.onnx')
print('Input name:', m.graph.input[0].name)
print('Input shape:', m.graph.input[0].type.tensor_type.shape)
"
```

### Check Parse Succeeded

```bash
ls -lh har/*.har
# Expected output:
# har/scrfd_10g_bnkps.har   ~MB
# har/arcface_r50.har        ~MB
# har/osnet_x1_0.har         ~MB
```

---

## Step 3 — Optimize (HAR → Quantized HAR) — GPU CRITICAL

This step converts float32 weights to INT8. With GPU, runs optimization level 2 (Bias Correction + Mixed Precision). Without GPU → level 0 → embedding collapse.

### Before Running — Start tmux (prevents SSH disconnect killing the job)

```bash
tmux new -s optimize
source /opt/datagold/model-optimisation/venv/bin/activate
cd /opt/datagold/model-optimisation
```

If disconnected: `tmux attach -t optimize`

### Run Optimize

```bash
# SCRFD (~30-60 min)
CUDA_VISIBLE_DEVICES=0 hailo optimize har/scrfd_10g_bnkps.har \
  --hw-arch hailo8 \
  --calib-set-path calib/scrfd_calib.npy \
  --model-script hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/scrfd_10g.alls \
  --output-har-path har/scrfd_10g_bnkps_quant.har \
  2>&1 | tee logs/scrfd_optimize.log

# ArcFace (~2-4 hours)
CUDA_VISIBLE_DEVICES=0 hailo optimize har/arcface_r50.har \
  --hw-arch hailo8 \
  --calib-set-path calib/arcface_calib.npy \
  --model-script hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/arcface_r50.alls \
  --output-har-path har/arcface_r50_quant.har \
  2>&1 | tee logs/arcface_optimize.log

# OSNet (~30-60 min) — use FIXED alls script
CUDA_VISIBLE_DEVICES=0 hailo optimize har/osnet_x1_0.har \
  --hw-arch hailo8 \
  --calib-set-path calib/osnet_calib.npy \
  --model-script osnet_x1_0_fixed.alls \
  --output-har-path har/osnet_x1_0_quant.har \
  2>&1 | tee logs/osnet_optimize.log
```

### OSNet Fixed ALLS Script

The original ALLS from hailo_model_zoo had wrong layer name `dense_conv79`. Fixed version:

```bash
cat > osnet_x1_0_fixed.alls << 'EOF'
normalization1 = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])
model_optimization_config(calibration, batch_size=8, calibset_size=1024)
pre_quantization_optimization(equalization, policy=disabled)
pre_quantization_optimization(activation_clipping, layers=[dw51], mode=percentile, clipping_values=[0, 99.75])
pre_quantization_optimization(activation_clipping, layers=[osnet_x1_0/conv79], mode=percentile, clipping_values=[0, 99.75])
post_quantization_optimization(finetune, policy=disabled)
post_quantization_optimization(bias_correction, policy=enabled)
EOF
```

### What to Watch in Optimize Logs

| Log Line | Meaning |
|----------|---------|
| `Created device /job:localhost/.../GPU:0` | GPU being used ✓ |
| `Loaded cuDNN version 91300` | cuDNN 9.13 active ✓ |
| `Using default optimization level of 2` | Full optimization running ✓ |
| `Starting Mixed Precision` | Level 2+ confirmed ✓ |
| `Bias Correction: 100%` | Bias correction completed ✓ |
| `falling back to CPU` | **GPU NOT USED — DO NOT PROCEED** ✗ |
| `optimization level: 0` | **CPU only — will cause embedding collapse** ✗ |

### SNR Values — What's Good

After optimize completes, check the SNR values in logs:

| Model | Output Layer | Acceptable SNR |
|-------|-------------|---------------|
| SCRFD | 9 output layers | > 15 dB (higher = better) |
| ArcFace | 1 output layer | > 20 dB |
| OSNet | 1 output layer | > 10 dB |

```
# SCRFD results we got (all good):
scrfd_10g_bnkps/output_layer1 SNR: 17.54 dB  ✓
scrfd_10g_bnkps/output_layer3 SNR: 34.06 dB  ✓
...

# OSNet result we got:
osnet_x1_0/output_layer1 SNR: 11.46 dB  ✓ (acceptable, finetune was disabled in ALLS)
```

---

## Step 4 — Compile (Quantized HAR → HEF)

Maps the quantized model onto Hailo-8 hardware layout.

```bash
# SCRFD
hailo compiler har/scrfd_10g_bnkps_quant.har \
  --hw-arch hailo8 \
  --output-dir hef/ \
  2>&1 | tee logs/scrfd_compile.log

# ArcFace
hailo compiler har/arcface_r50_quant.har \
  --hw-arch hailo8 \
  --output-dir hef/ \
  2>&1 | tee logs/arcface_compile.log

# OSNet
hailo compiler har/osnet_x1_0_quant.har \
  --hw-arch hailo8 \
  --output-dir hef/ \
  2>&1 | tee logs/osnet_compile.log
```

### Verify HEF Files

```bash
ls -lh hef/
# Expected sizes:
# scrfd_10g_bnkps.hef   ~6-8 MB
# arcface_r50.hef        ~30-40 MB
# osnet_x1_0.hef         ~8-12 MB

# Inspect tensor names (critical for runtime code)
hailo hef-info hef/scrfd_10g_bnkps.hef
hailo hef-info hef/arcface_r50.hef
hailo hef-info hef/osnet_x1_0.hef
```

---

## Step 5 — Copy HEFs to Raspberry Pi

```bash
# From GPU machine to Pi
scp hef/scrfd_10g_bnkps.hef pi@<PI_IP>:/path/to/models/
scp hef/arcface_r50.hef      pi@<PI_IP>:/path/to/models/
scp hef/osnet_x1_0.hef       pi@<PI_IP>:/path/to/models/
```

---

## Step 6 — Runtime Code Changes

### Confirmed Tensor Names (from Pi HailoRT 4.23.0 inspection)

| Model | Input Tensor | Output Tensors |
|-------|-------------|----------------|
| SCRFD | `scrfd_10g_bnkps/input_layer1` (640,640,3) | `conv41` (80,80,2) scores, `conv42` (80,80,8) bbox, `conv43` (80,80,20) kps — × 3 scales |
| ArcFace | `arcface_r50/input_layer1` (112,112,3) | `arcface_r50/fc1` (512,) |
| OSNet | `osnet_x1_0/input_layer1` (256,128,3) | `osnet_x1_0/output_layer1` (512,) |

> **Note:** Tensor names must be verified after each new compilation using `hailo hef-info` or the inspection script below.

### HailoRT 4.23.0 Correct API

```python
from hailo_platform import VDevice, HailoSchedulingAlgorithm
from hailo_platform import HailoStreamInterface, InferVStreams
from hailo_platform import InputVStreamParams, OutputVStreamParams
import numpy as np

# ONE VDevice for all models — cannot create multiple VDevices
target = VDevice()

def run_inference(network_group, input_data: dict) -> dict:
    """
    input_data: {tensor_name: np.ndarray shape (1,H,W,3) dtype uint8}
    returns: {tensor_name: np.ndarray}
    """
    params = network_group.create_params()
    ivp = InputVStreamParams.make(network_group)
    ovp = OutputVStreamParams.make(network_group)
    with network_group.activate(params):
        with InferVStreams(network_group, ivp, ovp) as pipe:
            results = pipe.infer(input_data)   # NOT send/recv
    return results
```

### Input Preprocessing for Each Model

```python
import cv2
import numpy as np

# ── SCRFD ──────────────────────────────────────────────────────────────────────
def preprocess_scrfd(frame_bgr):
    """Full frame → 640×640 uint8 NHWC"""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (640, 640))
    return np.expand_dims(resized.astype(np.uint8), axis=0)   # (1,640,640,3) uint8
    # DO NOT normalize — ALLS handles: (x - 127.5) / 128.0

# ── ArcFace ────────────────────────────────────────────────────────────────────
def preprocess_arcface(face_crop_bgr):
    """Aligned face crop → 112×112 uint8 NHWC"""
    rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (112, 112))
    return np.expand_dims(resized.astype(np.uint8), axis=0)   # (1,112,112,3) uint8
    # DO NOT normalize — ALLS handles: (x - 127.5) / 127.5

# ── OSNet ──────────────────────────────────────────────────────────────────────
def preprocess_osnet(person_crop_bgr):
    """Person body crop → 256×128 uint8 NHWC"""
    rgb = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (128, 256))                      # W=128, H=256
    return np.expand_dims(resized.astype(np.uint8), axis=0)   # (1,256,128,3) uint8
    # DO NOT normalize — ALLS handles ImageNet normalization
```

### SCRFD Output Decoding

SCRFD outputs 9 raw tensors. Score tensors are uint8 (0–255) and need dequantization:

```python
def decode_scrfd_outputs(outputs: dict, conf_threshold=0.5):
    """
    SCRFD outputs 9 tensors across 3 scales (80x80, 40x40, 20x20).
    Score tensors output uint8 [0-255] — divide by 255 before thresholding.
    """
    # Map output tensors by shape
    # (H,W,2)  → confidence scores  → divide by 255.0
    # (H,W,8)  → bounding boxes
    # (H,W,20) → keypoints

    faces = []
    for tensor_name, tensor_data in outputs.items():
        arr = tensor_data[0]  # remove batch dim → (H,W,C)
        H, W, C = arr.shape

        if C == 2:   # score tensor
            scores = arr.astype(np.float32) / 255.0   # dequantize uint8 → [0,1]
            # ... match with corresponding bbox/kps tensors for this scale

    return faces
```

### Loading All 3 Models on Pi

```python
from hailo_platform import VDevice
import hailo_platform

SCRFD_HEF   = "/path/to/models/scrfd_10g_bnkps.hef"
ARCFACE_HEF = "/path/to/models/arcface_r50.hef"
OSNET_HEF   = "/path/to/models/osnet_x1_0.hef"

# Single VDevice — shared across all models
target = VDevice()

# Load models
scrfd_hef   = hailo_platform.HailoRTException  # placeholder
hef_scrfd   = hailo_platform.Hef(SCRFD_HEF)
hef_arcface = hailo_platform.Hef(ARCFACE_HEF)
hef_osnet   = hailo_platform.Hef(OSNET_HEF)

ng_scrfd   = target.configure(hef_scrfd)[0]
ng_arcface = target.configure(hef_arcface)[0]
ng_osnet   = target.configure(hef_osnet)[0]
```

### Inspect Tensor Names on Pi (Run This After Copying HEFs)

```python
# inspect_tensors.py — run on Pi to confirm tensor names
from hailo_platform import VDevice, Hef

target = VDevice()

for model_path in [
    "/path/to/scrfd_10g_bnkps.hef",
    "/path/to/arcface_r50.hef",
    "/path/to/osnet_x1_0.hef"
]:
    hef = Hef(model_path)
    ng = target.configure(hef)[0]
    print(f"\n=== {model_path.split('/')[-1]} ===")
    for stream in ng.get_input_vstream_infos():
        print(f"  INPUT:  {stream.name}  shape={stream.shape}")
    for stream in ng.get_output_vstream_infos():
        print(f"  OUTPUT: {stream.name}  shape={stream.shape}")
```

---

## Accuracy Test — Verify Quantization Quality

Run this on Pi after copying HEFs to verify embedding quality:

```python
# test_accuracy.py — run on Pi
from hailo_platform import VDevice, Hef, InferVStreams, InputVStreamParams, OutputVStreamParams
import cv2, numpy as np

target = VDevice()
hef = Hef("/path/to/arcface_r50.hef")
ng = target.configure(hef)[0]

def get_embedding(img_path):
    img = cv2.imread(img_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (112, 112)).astype(np.uint8)
    inp = np.expand_dims(resized, axis=0)

    params = ng.create_params()
    ivp = InputVStreamParams.make(ng)
    ovp = OutputVStreamParams.make(ng)
    with ng.activate(params):
        with InferVStreams(ng, ivp, ovp) as pipe:
            results = pipe.infer({"arcface_r50/input_layer1": inp})

    emb = list(results.values())[0][0].astype(np.float32)
    return emb / np.linalg.norm(emb)  # L2 normalize

def cosine_similarity(a, b):
    return float(np.dot(a, b))

# Test with same person vs different person
emb_jolie1  = get_embedding("test_images/jolie1.jpg")
emb_jolie2  = get_embedding("test_images/jolie2.jpg")
emb_damon   = get_embedding("test_images/damon.jpg")

same_person = cosine_similarity(emb_jolie1, emb_jolie2)
diff_person = cosine_similarity(emb_jolie1, emb_damon)

print(f"Same person (jolie1 vs jolie2): {same_person:.4f}  (expected > 0.60)")
print(f"Diff person (jolie vs damon):   {diff_person:.4f}  (expected < 0.40)")
print(f"Gap: {same_person - diff_person:.4f}  (expected > 0.40)")

if same_person - diff_person > 0.4:
    print("PASS — Quantization is accurate")
else:
    print("FAIL — Embedding collapse detected, quantization failed")
```

**Pass/Fail Criteria:**

| Result | Same Person | Diff Person | Gap | Verdict |
|--------|------------|-------------|-----|---------|
| **PASS (GPU quant)** | > 0.60 | < 0.40 | > 0.40 | Correct |
| **FAIL (CPU quant)** | ~0.97 | ~0.97 | ~0.003 | Embedding collapse |

---

## Common Errors and Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `falling back to CPU` on hailo optimize | cuDNN not found or wrong version | Install cuDNN 9: `apt-get install libcudnn9-cuda-12` |
| `OSError: N requested and 992 written` | Disk full during memmap save | Free disk space, use memmap without double-save |
| `start_node_names and net_input_shapes keys must contain same names` | Wrong input tensor name in `--tensor-shapes` | Inspect ONNX: `m.graph.input[0].name` |
| `Layer osnet_x1_0/dense_conv79 not found` | ALLS script has wrong layer name | Use `osnet_x1_0_fixed.alls` with `conv79` |
| `HAILO_OUT_OF_PHYSICAL_DEVICES` | Multiple VDevice instances created | Use single shared `VDevice()` for all models |
| `InferVStreams has no attribute send` | Wrong HailoRT API (old docs) | Use `pipe.infer(input_dict)` not `send/recv` |
| Embedding collapse (similarity ~0.97 for all) | Optimization level 0 (CPU only) | Re-optimize on GPU machine |
| DFC dep conflicts after pip install | insightface/torch breaks pinned versions | Re-pin: `pip install "numpy==1.26.4" "scipy==1.12.0" ...` |
| `tee: logs/...: No such file or directory` | Logs directory missing | `mkdir -p logs` |
| `python: command not found` in venv | venv uses python3 | Run as root: `sudo su && source venv/bin/activate` |

---

## Quick Reference — Full Pipeline Commands

```bash
# === ENVIRONMENT SETUP ===
sudo su
source /opt/datagold/model-optimisation/venv/bin/activate
cd /opt/datagold/model-optimisation
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
mkdir -p har hef logs

# === CALIBRATION ===
python build_calib.py          # SCRFD + ArcFace (~10 min)
python build_osnet_calib.py    # OSNet (~2 min, auto-downloads Market-1501)

# === PARSE ===
hailo parser onnx onnx/scrfd_10g_bnkps.onnx --hw-arch hailo8 --tensor-shapes input.1=[1,3,640,640] --end-node-names Mul_113 Conv_111 Conv_114 Mul_139 Conv_137 Conv_140 Mul_165 Conv_163 Conv_166 --har-path har/scrfd_10g_bnkps.har
hailo parser onnx onnx/arcface_r50.onnx --hw-arch hailo8 --tensor-shapes input.1=[1,3,112,112] --har-path har/arcface_r50.har
hailo parser onnx onnx/osnet_x1_0.onnx --hw-arch hailo8 --tensor-shapes images=[1,3,256,128] --har-path har/osnet_x1_0.har

# === OPTIMIZE (run in tmux) ===
tmux new -s optimize
CUDA_VISIBLE_DEVICES=0 hailo optimize har/scrfd_10g_bnkps.har --hw-arch hailo8 --calib-set-path calib/scrfd_calib.npy --model-script hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/scrfd_10g.alls --output-har-path har/scrfd_10g_bnkps_quant.har
CUDA_VISIBLE_DEVICES=0 hailo optimize har/arcface_r50.har --hw-arch hailo8 --calib-set-path calib/arcface_calib.npy --model-script hailo_model_zoo/hailo_model_zoo/cfg/alls/generic/arcface_r50.alls --output-har-path har/arcface_r50_quant.har
CUDA_VISIBLE_DEVICES=0 hailo optimize har/osnet_x1_0.har --hw-arch hailo8 --calib-set-path calib/osnet_calib.npy --model-script osnet_x1_0_fixed.alls --output-har-path har/osnet_x1_0_quant.har

# === COMPILE ===
hailo compiler har/scrfd_10g_bnkps_quant.har --hw-arch hailo8 --output-dir hef/
hailo compiler har/arcface_r50_quant.har --hw-arch hailo8 --output-dir hef/
hailo compiler har/osnet_x1_0_quant.har --hw-arch hailo8 --output-dir hef/

# === VERIFY ===
ls -lh hef/
hailo hef-info hef/scrfd_10g_bnkps.hef
hailo hef-info hef/arcface_r50.hef
hailo hef-info hef/osnet_x1_0.hef
```

---

## What Changes in Application Code

### Files to Update After New HEFs

| File | What to Change |
|------|---------------|
| `hailo_face.py` | HEF paths, input tensor names, preprocessing (raw uint8, no normalization) |
| `reid_tracker.py` / ReID module | HEF path, input tensor name, preprocessing (raw uint8 256×128) |
| Any config/env file with model paths | Update HEF file paths |

### Key Code Rule

```python
# WRONG — old CPU-based InsightFace preprocessing
img = (img.astype(np.float32) - 127.5) / 127.5   # DO NOT DO THIS

# CORRECT — feed raw uint8, ALLS normalizes on chip
img = img.astype(np.uint8)                         # DO THIS
inp = np.expand_dims(img, axis=0)                  # (1, H, W, 3)
```

---

*Generated: 2026-04-21 | DFC Version: 3.33.1 | HailoRT: 4.23.0 | Hardware: Hailo-8 M.2 on Raspberry Pi 5*
