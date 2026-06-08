# ArcFace Static Percentile INT8 Report

## Model Paths

- FP32 model: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\models\fp32\w600k_r50_inferred.onnx`
- INT8 model: `onnx_quantization\models\int8\arcface_r50_static_percentile_int8_smoke.onnx`
- Calibration data: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\calibration\arcface_crops`
- Validation data: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\school_students`

## Quantization

- Method: Static INT8 Percentile calibration
- Percentile: 99.99
- Per-channel weights: False
- Calibration samples: 5
- Quantization time: 16.24 sec
- FP32 size: 166.31 MB
- INT8 size: 41.75 MB
- Size reduction: 74.90%

## FP32 vs INT8 Validation

- Validation images: 5
- Same-image cosine mean: 0.939358
- Same-image cosine p05/min: 0.900405 / 0.890860
- Embedding L2 mean: 3.685260
- FP32 latency mean/p95: 369.79 / 428.90 ms
- INT8 latency mean/p95: 160.34 / 230.64 ms
- Mean latency speedup: 2.31x
- Assessment: REVIEW REQUIRED

## Label Pair Check

- Pairs checked: 10
- FP32 best threshold: 0.731668
- FP32 pair accuracy: 0.9000
- INT8 pair accuracy at FP32 threshold: 0.7000
- FP32/INT8 decision agreement: 0.6000
- Pair cosine drift mean/p95: 0.077438 / 0.137125

## Recommendation

Deploy this INT8 model only if the assessment is PRODUCTION SAFE or better on a larger school CCTV validation set.
