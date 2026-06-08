# School Student Percentile INT8 Embedding Test

- Model: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\models\fp32\w600k_r50-inferred.onnx`
- Dataset: `C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\school_students`
- Images: 20
- Pair combinations: 190
- Mean embedding latency: 293.76 ms
- Max embedding latency: 363.83 ms

## Cosine Similarity Summary

- same student, different views: count=24, mean=0.749453, min=0.482152, max=0.924984
- different students: count=166, mean=0.654634, min=0.353769, max=0.843677
- different girl students: count=33, mean=0.658112, min=0.483733, max=0.836480
- different boy students: count=33, mean=0.714985, min=0.601865, max=0.795350
- girl vs boy: count=100, mean=0.633570, min=0.353769, max=0.843677

## Best Same/Different Threshold

- Threshold: 0.823897
- Pair classification accuracy: 0.9105

## Same Student View Matches

- A0-1.jpg vs A0-2.jpeg: 0.749300
- A0-1.jpg vs A0-3.jpeg: 0.719293
- A0-2.jpeg vs A0-3.jpeg: 0.800586
- A1-1.jpg vs A1-2.jpg: 0.522411
- A1-1.jpg vs A1-3.jpg: 0.634829
- A1-1.jpg vs A1-4.jpg: 0.482152
- A1-2.jpg vs A1-3.jpg: 0.671357
- A1-2.jpg vs A1-4.jpg: 0.556606
- A1-3.jpg vs A1-4.jpg: 0.622468
- A2-1.jpg vs A2-2.jpg: 0.883577
- A2-1.jpg vs A2-3.jpg: 0.823897
- A2-2.jpg vs A2-3.jpg: 0.809024
- B0-1.jpg vs B0-2.jpg: 0.731692
- B0-1.jpg vs B0-3.jpg: 0.644496
- B0-1.jpg vs B0-4.jpg: 0.653554
- B0-2.jpg vs B0-3.jpg: 0.773879
- B0-2.jpg vs B0-4.jpg: 0.829912
- B0-3.jpg vs B0-4.jpg: 0.749391
- B1-1.jpg vs B1-2.jpg: 0.924984
- B1-1.jpg vs B1-3.jpg: 0.861341
- B1-2.jpg vs B1-3.jpg: 0.913883
- B2-1.jpg vs B2-2.jpg: 0.903986
- B2-1.jpg vs B2-3.jpg: 0.857915
- B2-2.jpg vs B2-3.jpg: 0.866339

## Top Different-Student Similarities

- A0-2.jpeg vs B2-1.jpg (girl_vs_boy): 0.843677
- A0-2.jpeg vs A2-1.jpg (different_girl_students): 0.836480
- A0-2.jpeg vs A2-2.jpg (different_girl_students): 0.822525
- A0-2.jpeg vs B2-2.jpg (girl_vs_boy): 0.821350
- A0-2.jpeg vs A1-3.jpg (different_girl_students): 0.821016
- A2-2.jpg vs B2-2.jpg (girl_vs_boy): 0.818293
- A2-1.jpg vs B2-2.jpg (girl_vs_boy): 0.817763
- A2-2.jpg vs B2-1.jpg (girl_vs_boy): 0.808500
- A1-3.jpg vs B2-2.jpg (girl_vs_boy): 0.802508
- A2-3.jpg vs B2-2.jpg (girl_vs_boy): 0.797825
