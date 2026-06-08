import sys
import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL = r"../models/int8/arcface_r50_static_int8.onnx"


def preprocess(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((112, 112))

    x = np.asarray(img, dtype=np.float32)
    x = (x - 127.5) / 127.5
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, axis=0)

    return x


image_path = sys.argv[1]

session = ort.InferenceSession(
    MODEL,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

embedding = session.run(
    None,
    {input_name: preprocess(image_path)}
)[0]

embedding = embedding.flatten()
embedding = embedding / np.linalg.norm(embedding)
print(
    "[" +
    ", ".join(f"{x:.6f}" for x in embedding) +
    "]"
)