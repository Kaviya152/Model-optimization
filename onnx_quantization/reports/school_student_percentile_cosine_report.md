# School Student Percentile INT8 Embedding Test

- Model: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\models\int8\arcface_r50_static_percentile_int8.onnx`
- Dataset: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\school_students`
- Images: 20
- Pair combinations: 190
- Mean embedding latency: 161.93 ms
- Max embedding latency: 240.96 ms

## Cosine Similarity Summary

- same student, different views: count=24, mean=0.752976, min=0.442305, max=0.919885
- different students: count=166, mean=0.663507, min=0.396535, max=0.838427
- different girl students: count=33, mean=0.681466, min=0.476948, max=0.838427
- different boy students: count=33, mean=0.713540, min=0.594368, max=0.805323
- girl vs boy: count=100, mean=0.641069, min=0.396535, max=0.827264

## Best Same/Different Threshold

- Threshold: 0.845494
- Pair classification accuracy: 0.9105

## Same Student View Matches

- A0-1.jpg vs A0-2.jpeg: 0.804362
- A0-1.jpg vs A0-3.jpeg: 0.734406
- A0-2.jpeg vs A0-3.jpeg: 0.813944
- A1-1.jpg vs A1-2.jpg: 0.670129
- A1-1.jpg vs A1-3.jpg: 0.598860
- A1-1.jpg vs A1-4.jpg: 0.442305
- A1-2.jpg vs A1-3.jpg: 0.757407
- A1-2.jpg vs A1-4.jpg: 0.610705
- A1-3.jpg vs A1-4.jpg: 0.611367
- A2-1.jpg vs A2-2.jpg: 0.845494
- A2-1.jpg vs A2-3.jpg: 0.774343
- A2-2.jpg vs A2-3.jpg: 0.807791
- B0-1.jpg vs B0-2.jpg: 0.728358
- B0-1.jpg vs B0-3.jpg: 0.662611
- B0-1.jpg vs B0-4.jpg: 0.636048
- B0-2.jpg vs B0-3.jpg: 0.751700
- B0-2.jpg vs B0-4.jpg: 0.750542
- B0-3.jpg vs B0-4.jpg: 0.695841
- B1-1.jpg vs B1-2.jpg: 0.918754
- B1-1.jpg vs B1-3.jpg: 0.867505
- B1-2.jpg vs B1-3.jpg: 0.919885
- B2-1.jpg vs B2-2.jpg: 0.908744
- B2-1.jpg vs B2-3.jpg: 0.871468
- B2-2.jpg vs B2-3.jpg: 0.888856

## Top Different-Student Similarities

- A0-2.jpeg vs A2-2.jpg (different_girl_students): 0.838427
- A1-3.jpg vs B2-2.jpg (girl_vs_boy): 0.827264
- A1-2.jpg vs B0-1.jpg (girl_vs_boy): 0.812326
- A1-3.jpg vs B0-2.jpg (girl_vs_boy): 0.811653
- A2-3.jpg vs B2-2.jpg (girl_vs_boy): 0.808221
- B1-2.jpg vs B2-1.jpg (different_boy_students): 0.805323
- A1-3.jpg vs B2-1.jpg (girl_vs_boy): 0.803825
- B1-2.jpg vs B2-2.jpg (different_boy_students): 0.789179
- A2-3.jpg vs B2-1.jpg (girl_vs_boy): 0.787965
- A0-2.jpeg vs B0-3.jpg (girl_vs_boy): 0.786726
