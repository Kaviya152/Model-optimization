#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
validate_quantized_models.py

Production-grade validation for InsightFace quantized models.

VALIDATION:
    SCRFD:
        - Score tensor drift
        - Bounding-box tensor MAE
        - Landmark tensor MAE

    ArcFace:
        - Cosine similarity
        - Embedding L2 distance

FEATURES:
    - FP32 vs INT8 comparison
    - Production-safe metrics
    - Markdown report generation
    - CPU-only validation
    - Stable ONNX Runtime inference
"""

# =============================================================================
# IMPORTS
# =============================================================================

import argparse
import pathlib
import time

import numpy as np
import onnxruntime as ort

from PIL import Image

# =============================================================================
# PREPROCESSING
# =============================================================================


def preprocess_scrfd(img_path):

    img = Image.open(img_path).convert("RGB")

    img = img.resize((640, 640), Image.BILINEAR)

    arr = np.array(img).astype(np.float32)

    arr = (arr - 127.5) / 128.0

    arr = np.transpose(arr, (2, 0, 1))

    arr = np.expand_dims(arr, axis=0)

    return arr


def preprocess_arcface(img_path):

    img = Image.open(img_path).convert("RGB")

    img = img.resize((112, 112), Image.BILINEAR)

    arr = np.array(img).astype(np.float32)

    arr = (arr - 127.5) / 127.5

    arr = np.transpose(arr, (2, 0, 1))

    arr = np.expand_dims(arr, axis=0)

    return arr


# =============================================================================
# METRICS
# =============================================================================


def cosine_similarity(vec_a, vec_b):

    a = vec_a.flatten()
    b = vec_b.flatten()

    denom = (np.linalg.norm(a) * np.linalg.norm(b))

    if denom == 0:
        return 0.0

    return float(np.dot(a, b) / denom)


def l2_distance(vec_a, vec_b):

    return float(np.linalg.norm(vec_a.flatten() - vec_b.flatten()))


def mean_absolute_error(arr_a, arr_b):

    return float(np.mean(np.abs(arr_a - arr_b)))


# =============================================================================
# INFERENCE
# =============================================================================


def create_session(model_path):

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"]
    )

    return session


def run_inference(session, tensor):

    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {
            input_name: tensor
        }
    )

    return outputs


# =============================================================================
# SCRFD VALIDATION
# =============================================================================


def validate_scrfd(
    fp32_model,
    int8_model,
    dataset_dir,
):

    print("\n" + "=" * 80)
    print("VALIDATING SCRFD")
    print("=" * 80)

    fp32_session = create_session(fp32_model)
    int8_session = create_session(int8_model)

    image_paths = []

    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:

        image_paths.extend(
            pathlib.Path(dataset_dir).glob(ext)
        )

    image_paths = sorted(image_paths)

    if len(image_paths) == 0:
        raise RuntimeError("No validation images found.")

    score_errors = []
    bbox_errors = []
    landmark_errors = []

    latencies_fp32 = []
    latencies_int8 = []

    for idx, img_path in enumerate(image_paths):

        tensor = preprocess_scrfd(img_path)

        # ==============================================================
        # FP32
        # ==============================================================

        start = time.perf_counter()

        fp_outputs = run_inference(
            fp32_session,
            tensor
        )

        fp32_latency = (time.perf_counter() - start) * 1000

        latencies_fp32.append(fp32_latency)

        # ==============================================================
        # INT8
        # ==============================================================

        start = time.perf_counter()

        int8_outputs = run_inference(
            int8_session,
            tensor
        )

        int8_latency = (time.perf_counter() - start) * 1000

        latencies_int8.append(int8_latency)

        # ==============================================================
        # OUTPUT STRUCTURE
        # ==============================================================

        fp_scores = fp_outputs[0:3]
        fp_bboxes = fp_outputs[3:6]
        fp_landmarks = fp_outputs[6:9]

        int8_scores = int8_outputs[0:3]
        int8_bboxes = int8_outputs[3:6]
        int8_landmarks = int8_outputs[6:9]

        # ==============================================================
        # SCORE DRIFT
        # ==============================================================

        for fp_s, int8_s in zip(fp_scores, int8_scores):

            score_errors.append(
                mean_absolute_error(fp_s, int8_s)
            )

        # ==============================================================
        # BBOX DRIFT
        # ==============================================================

        for fp_b, int8_b in zip(fp_bboxes, int8_bboxes):

            bbox_errors.append(
                mean_absolute_error(fp_b, int8_b)
            )

        # ==============================================================
        # LANDMARK DRIFT
        # ==============================================================

        for fp_l, int8_l in zip(fp_landmarks, int8_landmarks):

            landmark_errors.append(
                mean_absolute_error(fp_l, int8_l)
            )

        print(
            f"[{idx + 1}/{len(image_paths)}] "
            f"{img_path.name}"
        )

    # =================================================================
    # FINAL METRICS
    # =================================================================

    results = {

        "score_mae":
            float(np.mean(score_errors)),

        "bbox_mae":
            float(np.mean(bbox_errors)),

        "landmark_mae":
            float(np.mean(landmark_errors)),

        "fp32_latency":
            float(np.mean(latencies_fp32)),

        "int8_latency":
            float(np.mean(latencies_int8)),
    }

    return results


# =============================================================================
# ARCFACE VALIDATION
# =============================================================================


def validate_arcface(
    fp32_model,
    int8_model,
    dataset_dir,
):

    print("\n" + "=" * 80)
    print("VALIDATING ARCFACE")
    print("=" * 80)

    fp32_session = create_session(fp32_model)
    int8_session = create_session(int8_model)

    image_paths = []

    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:

        image_paths.extend(
            pathlib.Path(dataset_dir).glob(ext)
        )

    image_paths = sorted(image_paths)

    if len(image_paths) == 0:
        raise RuntimeError("No validation images found.")

    cosine_scores = []
    l2_scores = []

    latencies_fp32 = []
    latencies_int8 = []

    for idx, img_path in enumerate(image_paths):

        tensor = preprocess_arcface(img_path)

        # ==============================================================
        # FP32
        # ==============================================================

        start = time.perf_counter()

        fp_output = run_inference(
            fp32_session,
            tensor
        )[0]

        fp32_latency = (time.perf_counter() - start) * 1000

        latencies_fp32.append(fp32_latency)

        # ==============================================================
        # INT8
        # ==============================================================

        start = time.perf_counter()

        int8_output = run_inference(
            int8_session,
            tensor
        )[0]

        int8_latency = (time.perf_counter() - start) * 1000

        latencies_int8.append(int8_latency)

        # ==============================================================
        # METRICS
        # ==============================================================

        cosine_scores.append(
            cosine_similarity(
                fp_output,
                int8_output
            )
        )

        l2_scores.append(
            l2_distance(
                fp_output,
                int8_output
            )
        )

        print(
            f"[{idx + 1}/{len(image_paths)}] "
            f"{img_path.name}"
        )

    # =================================================================
    # FINAL METRICS
    # =================================================================

    results = {

        "cosine_similarity":
            float(np.mean(cosine_scores)),

        "l2_distance":
            float(np.mean(l2_scores)),

        "fp32_latency":
            float(np.mean(latencies_fp32)),

        "int8_latency":
            float(np.mean(latencies_int8)),
    }

    return results


# =============================================================================
# REPORT GENERATION
# =============================================================================


def write_report(
    report_path,
    scrfd_results,
    arcface_results,
):

    with open(report_path, "w", encoding="utf-8") as f:

        f.write("# Quantization Validation Report\n\n")

        # ==============================================================
        # SCRFD
        # ==============================================================

        f.write("## SCRFD Validation\n\n")

        f.write(
            f"- Score MAE: "
            f"{scrfd_results['score_mae']:.6f}\n"
        )

        f.write(
            f"- Bounding Box MAE: "
            f"{scrfd_results['bbox_mae']:.6f}\n"
        )

        f.write(
            f"- Landmark MAE: "
            f"{scrfd_results['landmark_mae']:.6f}\n"
        )

        f.write(
            f"- FP32 Latency: "
            f"{scrfd_results['fp32_latency']:.2f} ms\n"
        )

        f.write(
            f"- INT8 Latency: "
            f"{scrfd_results['int8_latency']:.2f} ms\n"
        )

        f.write("\n")

        # ==============================================================
        # ARCFACE
        # ==============================================================

        f.write("## ArcFace Validation\n\n")

        f.write(
            f"- Cosine Similarity: "
            f"{arcface_results['cosine_similarity']:.6f}\n"
        )

        f.write(
            f"- Embedding L2 Distance: "
            f"{arcface_results['l2_distance']:.6f}\n"
        )

        f.write(
            f"- FP32 Latency: "
            f"{arcface_results['fp32_latency']:.2f} ms\n"
        )

        f.write(
            f"- INT8 Latency: "
            f"{arcface_results['int8_latency']:.2f} ms\n"
        )

        f.write("\n")

        # ==============================================================
        # PRODUCTION STATUS
        # ==============================================================

        f.write("## Production Assessment\n\n")

        if arcface_results["cosine_similarity"] >= 0.98:
            f.write("- ArcFace Quantization: PRODUCTION SAFE\n")
        else:
            f.write("- ArcFace Quantization: REVIEW REQUIRED\n")

        if scrfd_results["bbox_mae"] < 1.5:
            f.write("- SCRFD Quantization: PRODUCTION SAFE\n")
        else:
            f.write("- SCRFD Quantization: REVIEW REQUIRED\n")


# =============================================================================
# MAIN
# =============================================================================


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scrfd_fp32",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--scrfd_int8",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--arcface_fp32",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--arcface_int8",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--scrfd_data",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--arcface_data",
        required=True,
        type=pathlib.Path,
    )

    args = parser.parse_args()

    # =================================================================
    # VALIDATE SCRFD
    # =================================================================

    scrfd_results = validate_scrfd(
        fp32_model=args.scrfd_fp32,
        int8_model=args.scrfd_int8,
        dataset_dir=args.scrfd_data,
    )

    # =================================================================
    # VALIDATE ARCFACE
    # =================================================================

    arcface_results = validate_arcface(
        fp32_model=args.arcface_fp32,
        int8_model=args.arcface_int8,
        dataset_dir=args.arcface_data,
    )

    # =================================================================
    # REPORTS
    # =================================================================

    report_dir = pathlib.Path("reports")

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = report_dir / "validation_report.md"

    write_report(
        report_path=report_path,
        scrfd_results=scrfd_results,
        arcface_results=arcface_results,
    )

    # =================================================================
    # TERMINAL SUMMARY
    # =================================================================

    print("\n" + "=" * 80)
    print("VALIDATION COMPLETED")
    print("=" * 80)

    print("\nSCRFD RESULTS")
    print("-" * 40)

    print(f"Score MAE      : {scrfd_results['score_mae']:.6f}")
    print(f"BBox MAE       : {scrfd_results['bbox_mae']:.6f}")
    print(f"Landmark MAE   : {scrfd_results['landmark_mae']:.6f}")

    print("\nArcFace RESULTS")
    print("-" * 40)

    print(
        f"Cosine Similarity : "
        f"{arcface_results['cosine_similarity']:.6f}"
    )

    print(
        f"L2 Distance       : "
        f"{arcface_results['l2_distance']:.6f}"
    )

    print(f"\nReport saved to: {report_path}")


# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    main()