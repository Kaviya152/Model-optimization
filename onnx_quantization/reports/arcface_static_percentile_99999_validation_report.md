# ArcFace Static Percentile INT8 Report

## Model Paths

- FP32 model: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\models\fp32\w600k_r50_inferred.onnx`
- INT8 model: `onnx_quantization\models\int8\arcface_r50_static_percentile_99999_int8.onnx`
- Calibration data: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\calibration\arcface_crops`
- Validation data: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\school_students`

## Quantization

- Method: Static INT8 Percentile calibration
- Percentile: 99.999
- Per-channel weights: False
- Calibration samples: 100
- Quantization time: 164.87 sec
- FP32 size: 166.31 MB
- INT8 size: 41.75 MB
- Size reduction: 74.90%

## FP32 vs INT8 Validation

- Validation images: 20
- Same-image cosine mean: 0.958885
- Same-image cosine p05/min: 0.918880 / 0.889247
- Embedding L2 mean: 3.174666
- FP32 latency mean/p95: 399.30 / 523.31 ms
- INT8 latency mean/p95: 163.91 / 220.77 ms
- Mean latency speedup: 2.44x
- Assessment: REVIEW REQUIRED

## Label Pair Check

- Pairs checked: 190
- FP32 best threshold: 0.823897
- FP32 pair accuracy: 0.9105
- INT8 pair accuracy at FP32 threshold: 0.8842
- FP32/INT8 decision agreement: 0.9737
- Pair cosine drift mean/p95: 0.036445 / 0.102094

## Recommendation

Deploy this INT8 model only if the assessment is PRODUCTION SAFE or better on a larger school CCTV validation set.
