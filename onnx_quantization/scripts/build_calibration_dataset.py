#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_calibration_dataset.py

Production-grade calibration dataset builder for:

1. SCRFD Static INT8 PTQ calibration
2. ArcFace Static INT8 PTQ calibration

INPUT:
    Raw CCTV dataset folders

OUTPUT:
    data/calibration/
    ├── scrfd_scenes/
    └── arcface_crops/

PIPELINE:
    Raw CCTV Frames
            │
            ▼
    Scene Validation
            │
            ├──► Save full scene
            │
            ▼
    SCRFD Face Detection
            │
            ▼
    Face Quality Filtering
            │
            ▼
    Face Alignment
            │
            ▼
    Save 112x112 ArcFace crops

REQUIREMENTS:
    pip install insightface onnxruntime opencv-python numpy pillow tqdm
"""

import os
import cv2
import uuid
import shutil
import random
import pathlib
import traceback

import numpy as np

from tqdm import tqdm

try:
    from insightface.app import FaceAnalysis
except ImportError as e:
    raise ImportError('Failed to import FaceAnalysis from insightface.app. Ensure the insightface package is installed.') from e

# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]

# -----------------------------------------------------------------------------
# RAW CCTV DATASET FOLDERS
# -----------------------------------------------------------------------------

RAW_DATASET_FOLDERS = [
    pathlib.Path(r"C:\Users\kaviya.n\Downloads\school analytics\AnnaSalaiEntrance"),
    pathlib.Path(r"C:\Users\kaviya.n\Downloads\school analytics\AnnaNagar_Entrance"),
    pathlib.Path(r"C:\Users\kaviya.n\Downloads\school analytics\AnnaNagarSide_Entrance"),
    pathlib.Path(r"C:\Users\kaviya.n\Downloads\school analytics\AnnaSalaiDiamond Entrance"),
]

# -----------------------------------------------------------------------------
# OUTPUT CALIBRATION DATASETS
# -----------------------------------------------------------------------------

CALIBRATION_ROOT = BASE_DIR / "data" / "calibration"

SCRFD_SCENES_DIR = CALIBRATION_ROOT / "scrfd_scenes"
ARCFACE_CROPS_DIR = CALIBRATION_ROOT / "arcface_crops"

SCRFD_SCENES_DIR.mkdir(parents=True, exist_ok=True)
ARCFACE_CROPS_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# IMAGE SETTINGS
# -----------------------------------------------------------------------------

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Minimum acceptable face size
MIN_FACE_SIZE = 60

# Blur threshold
BLUR_THRESHOLD = 40.0

# Max scene images to collect
MAX_SCENES = 1000

# Max crops to collect
MAX_CROPS = 3000

# Random seed
SEED = 42

random.seed(SEED)

# =============================================================================
# INITIALIZE SCRFD DETECTOR
# =============================================================================

print("\nInitializing InsightFace detector...")

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=0,
    det_size=(640, 640)
)

print("✓ Detector initialized")

# =============================================================================
# HELPERS
# =============================================================================


def collect_all_images(folder_list):
    """Collect all image files from the provided folders, shuffled randomly."""
    image_paths = []
    for folder in folder_list:
        if not folder.exists():
            print(f"WARNING: Missing folder -> {folder}")
            continue
        for root, _, files in os.walk(folder):
            for file in files:
                path = pathlib.Path(root) / file
                if path.suffix.lower() in VALID_EXTENSIONS:
                    image_paths.append(path)
    random.shuffle(image_paths)
    return image_paths


def is_blurry(image):
    """Return True if the image is considered blurry based on Laplacian variance."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < BLUR_THRESHOLD


def align_face(image, landmarks):
    """Simple face alignment using eye coordinates from landmarks."""
    left_eye, right_eye = landmarks[0], landmarks[1]
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dy, dx))
    eyes_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
    rotation_matrix = cv2.getRotationMatrix2D(eyes_center, angle, scale=1.0)
    aligned = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC)
    return aligned


def crop_face(image, bbox, margin=0.25):
    """Crop the face region with an optional margin around the bounding box."""
    x1, y1, x2, y2 = bbox.astype(int)
    width = x2 - x1
    height = y2 - y1
    mx = int(width * margin)
    my = int(height * margin)
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(image.shape[1], x2 + mx)
    y2 = min(image.shape[0], y2 + my)
    return image[y1:y2, x1:x2]

# =============================================================================
# DATASET GENERATION
# =============================================================================


def build_scrfd_dataset(image_paths):
    print("\n" + "=" * 80)
    print("BUILDING SCRFD CALIBRATION DATASET")
    print("=" * 80)
    saved = 0
    skipped = 0
    for img_path in tqdm(image_paths):
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                skipped += 1
                continue
            output_name = f"{uuid.uuid4().hex}.jpg"
            output_path = SCRFD_SCENES_DIR / output_name
            cv2.imwrite(str(output_path), image)
            saved += 1
            if saved >= MAX_SCENES:
                break
        except Exception:
            skipped += 1
    print("\nSCRFD Dataset Completed")
    print(f"Saved   : {saved}")
    print(f"Skipped : {skipped}")


def build_arcface_dataset(image_paths):
    print("\n" + "=" * 80)
    print("BUILDING ARCFACE CALIBRATION DATASET")
    print("=" * 80)
    saved = 0
    skipped = 0
    for img_path in tqdm(image_paths):
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                skipped += 1
                continue
            faces = app.get(image)
            if len(faces) == 0:
                skipped += 1
                continue
            for face in faces:
                bbox = face.bbox
                x1, y1, x2, y2 = bbox.astype(int)
                width = x2 - x1
                height = y2 - y1
                if width < MIN_FACE_SIZE or height < MIN_FACE_SIZE:
                    continue
                landmarks = face.kps
                aligned = align_face(image, landmarks)
                crop = crop_face(aligned, bbox)
                if crop.size == 0:
                    continue
                if is_blurry(crop):
                    continue
                crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
                output_name = f"{uuid.uuid4().hex}.jpg"
                output_path = ARCFACE_CROPS_DIR / output_name
                cv2.imwrite(str(output_path), crop)
                saved += 1
                if saved >= MAX_CROPS:
                    break
            if saved >= MAX_CROPS:
                break
        except Exception:
            skipped += 1
            print(f"\nERROR processing: {img_path}")
            traceback.print_exc()
    print("\nArcFace Dataset Completed")
    print(f"Saved   : {saved}")
    print(f"Skipped : {skipped}")

# =============================================================================
# DATASET VALIDATION
# =============================================================================

def validate_dataset(dataset_dir, expected_size=None):
    print("\n" + "=" * 80)
    print(f"VALIDATING DATASET: {dataset_dir.name}")
    print("=" * 80)
    valid = 0
    invalid = 0
    for file in dataset_dir.glob("*"):
        try:
            image = cv2.imread(str(file))
            if image is None:
                invalid += 1
                continue
            h, w = image.shape[:2]
            if expected_size is not None:
                ew, eh = expected_size
                if (w, h) != (ew, eh):
                    invalid += 1
                    continue
            valid += 1
        except Exception:
            invalid += 1
    print(f"Valid Images   : {valid}")
    print(f"Invalid Images : {invalid}")

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "=" * 80)
    print("BUILDING CALIBRATION DATASETS")
    print("=" * 80)
    # Clean old datasets
    if SCRFD_SCENES_DIR.exists():
        shutil.rmtree(SCRFD_SCENES_DIR)
    if ARCFACE_CROPS_DIR.exists():
        shutil.rmtree(ARCFACE_CROPS_DIR)
    SCRFD_SCENES_DIR.mkdir(parents=True, exist_ok=True)
    ARCFACE_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    # Collect raw images
    image_paths = collect_all_images(RAW_DATASET_FOLDERS)
    if len(image_paths) == 0:
        raise RuntimeError("No raw CCTV images found.")
    print(f"\nCollected Raw Images: {len(image_paths)}")
    # Build datasets
    build_scrfd_dataset(image_paths)
    build_arcface_dataset(image_paths)
    # Validate
    validate_dataset(SCRFD_SCENES_DIR)
    validate_dataset(ARCFACE_CROPS_DIR, expected_size=(112, 112))
    # Summary
    print("\n" + "=" * 80)
    print("DATASET GENERATION COMPLETED")
    print("=" * 80)
    print("\nGenerated Datasets:")
    print(f"  ✓ {SCRFD_SCENES_DIR}")
    print(f"  ✓ {ARCFACE_CROPS_DIR}")
    print("\nNext Step:")
    print("  Run calibrate_and_quantize.py")

# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    main()
