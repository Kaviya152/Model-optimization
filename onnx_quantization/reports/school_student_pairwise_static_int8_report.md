# School Student Percentile INT8 Embedding Test

- Model: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\models\int8\arcface_r50_static_int8.onnx`
- Dataset: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\school_students`
- Images: 20
- Pair combinations: 190
- Mean embedding latency: 141.54 ms
- Max embedding latency: 233.69 ms

## Cosine Similarity Summary

- same student, different views: count=24, mean=0.736815, min=0.530659, max=0.908714
- different students: count=166, mean=0.665098, min=0.411679, max=0.844780
- different girl students: count=33, mean=0.667888, min=0.500553, max=0.842352
- different boy students: count=33, mean=0.720497, min=0.587846, max=0.835982
- girl vs boy: count=100, mean=0.645896, min=0.411679, max=0.844780

## Best Same/Different Threshold

- Threshold: 0.871962
- Pair classification accuracy: 0.9000

## Same Student View Matches

- A0-1.jpg vs A0-2.jpeg: 0.773020
- A0-1.jpg vs A0-3.jpeg: 0.746094
- A0-2.jpeg vs A0-3.jpeg: 0.771127
- A1-1.jpg vs A1-2.jpg: 0.622246
- A1-1.jpg vs A1-3.jpg: 0.638893
- A1-1.jpg vs A1-4.jpg: 0.530659
- A1-2.jpg vs A1-3.jpg: 0.668319
- A1-2.jpg vs A1-4.jpg: 0.593298
- A1-3.jpg vs A1-4.jpg: 0.648418
- A2-1.jpg vs A2-2.jpg: 0.825172
- A2-1.jpg vs A2-3.jpg: 0.744893
- A2-2.jpg vs A2-3.jpg: 0.733112
- B0-1.jpg vs B0-2.jpg: 0.706384
- B0-1.jpg vs B0-3.jpg: 0.637925
- B0-1.jpg vs B0-4.jpg: 0.603143
- B0-2.jpg vs B0-3.jpg: 0.745354
- B0-2.jpg vs B0-4.jpg: 0.772040
- B0-3.jpg vs B0-4.jpg: 0.689028
- B1-1.jpg vs B1-2.jpg: 0.906742
- B1-1.jpg vs B1-3.jpg: 0.786173
- B1-2.jpg vs B1-3.jpg: 0.871962
- B2-1.jpg vs B2-2.jpg: 0.908714
- B2-1.jpg vs B2-3.jpg: 0.880862
- B2-2.jpg vs B2-3.jpg: 0.879982

## Top Different-Student Similarities

- A0-2.jpeg vs B2-1.jpg (girl_vs_boy): 0.844780
- A0-2.jpeg vs A2-2.jpg (different_girl_students): 0.842352
- A1-3.jpg vs B2-2.jpg (girl_vs_boy): 0.836643
- B0-2.jpg vs B1-2.jpg (different_boy_students): 0.835982
- B0-2.jpg vs B2-2.jpg (different_boy_students): 0.832785
- A0-2.jpeg vs B2-2.jpg (girl_vs_boy): 0.827973
- B0-2.jpg vs B2-1.jpg (different_boy_students): 0.819564
- A1-3.jpg vs B2-1.jpg (girl_vs_boy): 0.819361
- A2-2.jpg vs B2-2.jpg (girl_vs_boy): 0.819190
- A2-2.jpg vs B2-1.jpg (girl_vs_boy): 0.818444
