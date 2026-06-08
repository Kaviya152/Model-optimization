# School Student Percentile INT8 Embedding Test

- Model: `onnx_quantization\models\int8\arcface_r50_dynamic_int8.onnx`
- Dataset: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\school_students`
- Images: 20
- Pair combinations: 190
- Mean embedding latency: 2702.54 ms
- Max embedding latency: 5951.49 ms

## Cosine Similarity Summary

- same student, different views: count=24, mean=0.746846, min=0.445562, max=0.918346
- different students: count=166, mean=0.663026, min=0.373235, max=0.860084
- different girl students: count=33, mean=0.667943, min=0.448417, max=0.844845
- different boy students: count=33, mean=0.712972, min=0.611395, max=0.812182
- girl vs boy: count=100, mean=0.644922, min=0.373235, max=0.860084

## Best Same/Different Threshold

- Threshold: 0.838590
- Pair classification accuracy: 0.8947

## Same Student View Matches

- A0-1.jpg vs A0-2.jpeg: 0.767996
- A0-1.jpg vs A0-3.jpeg: 0.717538
- A0-2.jpeg vs A0-3.jpeg: 0.825693
- A1-1.jpg vs A1-2.jpg: 0.599253
- A1-1.jpg vs A1-3.jpg: 0.596252
- A1-1.jpg vs A1-4.jpg: 0.445562
- A1-2.jpg vs A1-3.jpg: 0.742109
- A1-2.jpg vs A1-4.jpg: 0.611292
- A1-3.jpg vs A1-4.jpg: 0.629202
- A2-1.jpg vs A2-2.jpg: 0.855398
- A2-1.jpg vs A2-3.jpg: 0.768665
- A2-2.jpg vs A2-3.jpg: 0.808326
- B0-1.jpg vs B0-2.jpg: 0.742895
- B0-1.jpg vs B0-3.jpg: 0.646875
- B0-1.jpg vs B0-4.jpg: 0.648846
- B0-2.jpg vs B0-3.jpg: 0.733988
- B0-2.jpg vs B0-4.jpg: 0.809872
- B0-3.jpg vs B0-4.jpg: 0.704414
- B1-1.jpg vs B1-2.jpg: 0.908297
- B1-1.jpg vs B1-3.jpg: 0.838590
- B1-2.jpg vs B1-3.jpg: 0.902332
- B2-1.jpg vs B2-2.jpg: 0.918346
- B2-1.jpg vs B2-3.jpg: 0.841142
- B2-2.jpg vs B2-3.jpg: 0.861420

## Top Different-Student Similarities

- A0-2.jpeg vs B2-1.jpg (girl_vs_boy): 0.860084
- A2-2.jpg vs B2-1.jpg (girl_vs_boy): 0.848043
- A0-2.jpeg vs A2-2.jpg (different_girl_students): 0.844845
- A1-3.jpg vs B2-2.jpg (girl_vs_boy): 0.836281
- A0-2.jpeg vs A2-1.jpg (different_girl_students): 0.828615
- A2-2.jpg vs B2-2.jpg (girl_vs_boy): 0.825036
- A0-2.jpeg vs B2-2.jpg (girl_vs_boy): 0.824351
- A1-3.jpg vs B2-1.jpg (girl_vs_boy): 0.824276
- A0-2.jpeg vs A1-3.jpg (different_girl_students): 0.820418
- B0-2.jpg vs B1-1.jpg (different_boy_students): 0.812182
