# ArcFace Quantization Validation Report

## Dynamic INT8 Validation

- Cosine Similarity: 0.966503
- Embedding L2 Distance: 4.030217
- FP32 Latency: 255.85 ms
- Dynamic INT8 Latency: 2033.93 ms
- Assessment: REVIEW REQUIRED

## Static INT8 Validation

- Cosine Similarity: 0.919663
- Embedding L2 Distance: 6.308534
- FP32 Latency: 248.53 ms
- Static INT8 Latency: 89.52 ms
- Assessment: REVIEW REQUIRED

## Final Recommendation

- Recommended Deployment: DYNAMIC INT8
