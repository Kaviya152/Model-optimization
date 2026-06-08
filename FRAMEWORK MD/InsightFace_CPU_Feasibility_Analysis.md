# InsightFace CPU Feasibility and Quantization Analysis

**Project:** School CCTV Analytics System v4.0  
**Context:** Verification of CPU Feasibility for Face Detection & Recognition  
**Scope:** Document-level alignment check between PRD and TAD, and detailed path to CPU-only feasibility.

---

## 1. Executive Summary

This feasibility analysis confirms that the **Product Requirements Document (PRD)** and the **Technical Architecture Document (TAD)** are **correct and aligned** regarding the choice of the face analysis model stack: **InsightFace (SCRFD for detection + ArcFace for recognition)**. 

However, given the strict **CPU-only, desktop-class deployment constraints** (minimum $\ge$ 15 FPS per stream, low memory footprint, and sub-second alert latency), running these models in raw FP32 precision on low-cost CPU hardware presents a significant performance risk. 

**Core Verdict:**  
InsightFace is highly feasible, lightweight, and performant for this project **specifically and only if we quantize the models to INT8 and calibrate them using Static Post-Training Quantization (PTQ)**. This unlocks up to 4x throughput gains and significant RAM reductions, fully aligning with the CPU-first baseline without requiring expensive GPU upgrades.

---

## 2. Alignment of PRD/PRT and TAD on InsightFace

An audit of `PRD_School_CCTV.md` and `TAD_School_CCTV.md` shows full, correct alignment on the face recognition subsystem:

*   **Model Selection**: Both documents agree on using the InsightFace ecosystem, utilizing the **SCRFD-10G** model for real-time face detection (outputting bounding boxes) and the **ArcFace w600k_r50** model for generating 512-dimensional face embeddings.
*   **Retrieval Stack**: Both documents correctly utilize a **FAISS Vector Database (`IndexFlatIP`)** for exact cosine similarity searches against the enrolled school registry.
*   **No Retraining Rule**: In alignment with PRD §12, both documents agree that no neural network retraining should be performed; instead, accuracy improvements are driven by multi-template enrollment, threshold calibration, and async review.
*   **CPU Deployment Constraint**: Both specify deployment on a single on-premises desktop-class machine without the hardware cost of a GPU.

---

## 3. Why Quantization is the Key to CPU Feasibility

Running SCRFD and ArcFace in FP32 precision can consume excessive CPU cycles and memory bandwidth, which risks dropping the overall pipeline frame rate below the target 15 FPS, especially when multiple camera feeds are active.

By applying **Static INT8 Post-Training Quantization (PTQ)**:
1.  **Model Size Reduction**: Shrinks model weight files by **75%** (e.g., from ~100MB to ~25MB).
2.  **Inference Speedup**: Converts floating-point operations into integer arithmetic. Modern CPUs can execute many more integer instructions per cycle using AVX-2, AVX-512, or Intel VNNI (Vector Neural Network Instructions).
3.  **Memory Footprint Savings**: Dramatically lowers peak RAM consumption during active streaming.

---

## 4. The Critical Role of Calibration

Unlike dynamic quantization, **Static INT8 PTQ** requires a calibration step. This is **not training or fine-tuning** (no model weights are updated via backpropagation), but rather a telemetry process:

```text
Pretrained FP32 ONNX Model
   + 200–1000 representative CCTV frames (Calibration Dataset)
   ──> Analyze activation ranges, calculate scale and zero-point values
   ──> Generate optimized INT8 Model
```

### Calibration Data Best Practices
To prevent accuracy regression (e.g., elevation of False Acceptance or False Rejection rates), the calibration dataset must represent the real-world deployment environment:
*   **SCRFD Calibration**: 200–1000 raw frames from the actual school CCTV cameras (covering varied lighting, playground/corridor distances, and crowd density).
*   **ArcFace Calibration**: 500–2000 aligned 112x112 face crops, including edge-case angles, partial face occlusions (masks/caps), and low-contrast indoor lighting.

---

## 5. CPU Deployment Runtimes

Depending on the final hardware profile, two highly optimized runtimes are feasible:

```text
                          ┌───────────────────────────┐
                          │    Quantized INT8 Model   │
                          └─────────────┬─────────────┘
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
     [ ONNX Runtime INT8 ]                         [ OpenVINO NNCF INT8 ]
  • Generic, cross-platform                    • Intel CPU-specific optimization
  • AMD, ARM, and Intel CPUs                   • Leverages VNNI & DL Boost
  • Safest first-choice path                   • Max performance on Intel CPUs
```

---

## 6. Validation and Test Gate Plan

To verify that the quantized models satisfy both the accuracy and performance gates, the following test suite must be run on the calibration and holdout sets:

| Target Metric | Measurement Tool | CPU Feasibility Gate | Action if Failed |
| :--- | :--- | :--- | :--- |
| **Throughput (FPS)** | Pipeline telemetry logs | $\ge$ 15 FPS per active stream | Adjust `FRAME_SAMPLE_INTERVAL` (sampling every Nth frame) |
| **Peak RAM** | System metrics (`psutil`) | Fits comfortably in 8 GB (for demo) / 16 GB (for prod) | Benchmark OpenVINO INT8 or quantize ReID `0277` |
| **Alert Latency** | AlertEngine logs | $\le$ 1.0 second from event to channel send | Optimize WebSocket delivery; disable blocking operations |
| **Detection Quality** | SCRFD test harness | No increase in missed face boxes compared to FP32 | Adjust SCRFD confidence score thresholds |
| **Similarity Separation** | Cosine metric logs | Same-person vectors must cleanly separate from strangers | Recalibrate `STRICT_MATCH_THRESHOLD` and `REVIEW_MIN_SCORE_GAP` |

---

## 7. Operational Workflow Recommendation

To safely implement the quantized InsightFace models, the following steps must be followed once the codebase is imported:

1.  **Establish FP32 Baseline**: Run the pipeline in FP32 precision to gather baseline FPS, RAM, and alert latency.
2.  **Collect Calibration Pack**: Extract a small set of representative CCTV clips from the target cameras.
3.  **Execute PTQ Static Quantization**: Run the static quantization script using ONNX Runtime or OpenVINO NNCF.
4.  **Re-register the Gallery**: Re-extract face templates from the enrollment photos using the new **INT8 ArcFace** model to avoid embedding drift.
5.  **Tuning**: Recalibrate matching thresholds to accommodate the quantized embedding space.
6.  **Sign-Off**: Deploy the INT8 stack once performance matches the 15 FPS CPU limit and accuracy remains within stakeholder limits.
