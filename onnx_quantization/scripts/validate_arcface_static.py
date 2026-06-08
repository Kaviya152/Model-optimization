#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
validate_arcface_static.py

ArcFace Quantization Validation

VALIDATES:
    1. FP32 vs Dynamic INT8
    2. FP32 vs Static INT8

METRICS:
    - Cosine similarity
    - Embedding L2 distance
    - CPU latency

OUTPUT:
    reports/validation_report.md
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

    denom = np.linalg.norm(a) * np.linalg.norm(b)

    if denom == 0:
        return 0.0

    return float(np.dot(a, b) / denom)


def l2_distance(vec_a, vec_b):

    return float(
        np.linalg.norm(
            vec_a.flatten() - vec_b.flatten()
        )
    )


# =============================================================================
# SESSION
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

    return outputs[0]


# =============================================================================
# VALIDATION
# =============================================================================

def validate_model_pair(
    fp32_model,
    quant_model,
    dataset_dir,
    label,
):

    print("\n" + "=" * 80)
    print(f"VALIDATING: {label}")
    print("=" * 80)

    fp32_session = create_session(fp32_model)

    quant_session = create_session(quant_model)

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

    fp32_latencies = []

    quant_latencies = []

    for idx, img_path in enumerate(image_paths):

        tensor = preprocess_arcface(img_path)

        # ==============================================================
        # FP32
        # ==============================================================

        start = time.perf_counter()

        fp32_output = run_inference(
            fp32_session,
            tensor
        )

        fp32_latency = (
            time.perf_counter() - start
        ) * 1000

        fp32_latencies.append(fp32_latency)

        # ==============================================================
        # QUANTIZED
        # ==============================================================

        start = time.perf_counter()

        quant_output = run_inference(
            quant_session,
            tensor
        )

        quant_latency = (
            time.perf_counter() - start
        ) * 1000

        quant_latencies.append(quant_latency)

        # ==============================================================
        # METRICS
        # ==============================================================

        cosine_scores.append(
            cosine_similarity(
                fp32_output,
                quant_output
            )
        )

        l2_scores.append(
            l2_distance(
                fp32_output,
                quant_output
            )
        )

        print(
            f"[{idx + 1}/{len(image_paths)}] "
            f"{img_path.name}"
        )

    results = {

        "cosine_similarity":
            float(np.mean(cosine_scores)),

        "l2_distance":
            float(np.mean(l2_scores)),

        "fp32_latency":
            float(np.mean(fp32_latencies)),

        "quant_latency":
            float(np.mean(quant_latencies)),
    }

    return results


# =============================================================================
# REPORT
# =============================================================================

def production_status(cosine_score):

    if cosine_score >= 0.99:
        return "EXCELLENT"

    elif cosine_score >= 0.985:
        return "PRODUCTION SAFE"

    elif cosine_score >= 0.97:
        return "ACCEPTABLE"

    else:
        return "REVIEW REQUIRED"


def write_report(
    report_path,
    dynamic_results,
    static_results,
):

    with open(report_path, "w", encoding="utf-8") as f:

        f.write("# ArcFace Quantization Validation Report\n\n")

        # ==============================================================
        # DYNAMIC INT8
        # ==============================================================

        f.write("## Dynamic INT8 Validation\n\n")

        f.write(
            f"- Cosine Similarity: "
            f"{dynamic_results['cosine_similarity']:.6f}\n"
        )

        f.write(
            f"- Embedding L2 Distance: "
            f"{dynamic_results['l2_distance']:.6f}\n"
        )

        f.write(
            f"- FP32 Latency: "
            f"{dynamic_results['fp32_latency']:.2f} ms\n"
        )

        f.write(
            f"- Dynamic INT8 Latency: "
            f"{dynamic_results['quant_latency']:.2f} ms\n"
        )

        f.write(
            f"- Assessment: "
            f"{production_status(dynamic_results['cosine_similarity'])}\n"
        )

        f.write("\n")

        # ==============================================================
        # STATIC INT8
        # ==============================================================

        f.write("## Static INT8 Validation\n\n")

        f.write(
            f"- Cosine Similarity: "
            f"{static_results['cosine_similarity']:.6f}\n"
        )

        f.write(
            f"- Embedding L2 Distance: "
            f"{static_results['l2_distance']:.6f}\n"
        )

        f.write(
            f"- FP32 Latency: "
            f"{static_results['fp32_latency']:.2f} ms\n"
        )

        f.write(
            f"- Static INT8 Latency: "
            f"{static_results['quant_latency']:.2f} ms\n"
        )

        f.write(
            f"- Assessment: "
            f"{production_status(static_results['cosine_similarity'])}\n"
        )

        f.write("\n")

        # ==============================================================
        # FINAL DECISION
        # ==============================================================

        f.write("## Final Recommendation\n\n")

        if (
            static_results["cosine_similarity"]
            >
            dynamic_results["cosine_similarity"]
        ):

            f.write(
                "- Recommended Deployment: "
                "STATIC INT8\n"
            )

        else:

            f.write(
                "- Recommended Deployment: "
                "DYNAMIC INT8\n"
            )


# =============================================================================
# MAIN
# =============================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fp32",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--dynamic_int8",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--static_int8",
        required=True,
        type=pathlib.Path,
    )

    parser.add_argument(
        "--data",
        required=True,
        type=pathlib.Path,
    )

    args = parser.parse_args()

    # ==============================================================
    # DYNAMIC INT8 VALIDATION
    # ==============================================================

    dynamic_results = validate_model_pair(
        fp32_model=args.fp32,
        quant_model=args.dynamic_int8,
        dataset_dir=args.data,
        label="FP32 vs Dynamic INT8",
    )

    # ==============================================================
    # STATIC INT8 VALIDATION
    # ==============================================================

    static_results = validate_model_pair(
        fp32_model=args.fp32,
        quant_model=args.static_int8,
        dataset_dir=args.data,
        label="FP32 vs Static INT8",
    )

    # ==============================================================
    # REPORT
    # ==============================================================

    report_dir = pathlib.Path("reports")

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = report_dir / "validation_report.md"

    write_report(
        report_path,
        dynamic_results,
        static_results,
    )

    # ==============================================================
    # TERMINAL SUMMARY
    # ==============================================================

    print("\n" + "=" * 80)
    print("VALIDATION COMPLETED")
    print("=" * 80)

    print("\nDYNAMIC INT8 RESULTS")
    print("-" * 40)

    print(
        f"Cosine Similarity : "
        f"{dynamic_results['cosine_similarity']:.6f}"
    )

    print(
        f"L2 Distance       : "
        f"{dynamic_results['l2_distance']:.6f}"
    )

    print(
        f"Latency            : "
        f"{dynamic_results['quant_latency']:.2f} ms"
    )

    print("\nSTATIC INT8 RESULTS")
    print("-" * 40)

    print(
        f"Cosine Similarity : "
        f"{static_results['cosine_similarity']:.6f}"
    )

    print(
        f"L2 Distance       : "
        f"{static_results['l2_distance']:.6f}"
    )

    print(
        f"Latency            : "
        f"{static_results['quant_latency']:.2f} ms"
    )

    print(f"\nReport saved to: {report_path}")


# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    main()
