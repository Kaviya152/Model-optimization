'''
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL = str(Path(__file__).resolve().parents[2] / "onnx_quantization" / "models" / "int8" / "arcface_r50_dynamic_int8.onnx")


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
'''
import os
import sys
import numpy as np
from PIL import Image
import onnxruntime as ort

# ============================================================
# CONFIGURATION
# ============================================================
# Absolute path to your student folder
DATASET_DIR = r"C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\data\school_students"

# Update this path to your actual ONNX model file location
MODEL_PATH = r"C:\Users\kaviya.n\Downloads\school analytics\onnx_quantization\models\int8\arcface_r50_dynamic_int8.onnx"

# ============================================================
# OPTIMIZED SESSION CREATION
# ============================================================
def create_session():
    so = ort.SessionOptions()
    # Enable all graph optimizations for lower latency
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Optimize CPU threads (avoids overloading logical cores)
    so.intra_op_num_threads = 4 
    so.inter_op_num_threads = 1
    
    session = ort.InferenceSession(MODEL_PATH, sess_options=so, providers=["CPUExecutionProvider"])
    return session

# ============================================================
# PREPROCESSING
# ============================================================
def preprocess(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((112, 112))
    img = np.asarray(img, dtype=np.float32)
    img = (img - 127.5) / 127.5
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

# ============================================================
# MAIN BATCH PROCESSOR
# ============================================================
def main():
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Directory not found -> {DATASET_DIR}")
        return

    print("Initializing optimized ONNX Runtime session...")
    session = create_session()
    input_name = session.get_inputs()[0].name

    # Filter for image extensions
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    images = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(valid_exts)]
    
    total_images = len(images)
    print(f"Found {total_images} images inside the folder. Processing started...\n")

    if total_images == 0:
        print("No valid images found. Check your file extensions!")
        return

    # Loop through all images sequentially for optimal CPU stability
    for idx, img_name in enumerate(images, 1):
        img_path = os.path.join(DATASET_DIR, img_name)
        
        try:
            # Preprocess and Run inference
            input_tensor = preprocess(img_path)
            embeddings = session.run(None, {input_name: input_tensor})[0]
            
            # Flatten embedding array
            embedding_vector = embeddings.flatten()
            
            # L2 Normalization (Mandatory for accurate Cosine Similarity later!)
            embedding_vector /= np.linalg.norm(embedding_vector)

            print(f"[{idx}/{total_images}] Processed successfully: {img_name}")
            
            # TODO: Append your 'embedding_vector' to your reports/embeddings.csv here
            
        except Exception as e:
            print(f"[{idx}/{total_images}] Error processing {img_name}: {e}")

    print("\n All images processed successfully!")

if __name__ == "__main__":
    main()