#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Windows-safe static INT8 quantization for InsightFace ArcFace-R50.

The default calibration mode is Percentile, because ArcFace embeddings are
sensitive to activation outliers. The script also validates FP32 vs INT8 output
drift and CPU latency so the generated model is not judged by file creation
alone.
"""

import argparse
import gc
import importlib
import itertools
import os
import pathlib
import random
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

import onnxruntime.quantization.quant_utils as quant_utils
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

calibrate_module = importlib.import_module("onnxruntime.quantization.calibrate")
quantize_module = importlib.import_module("onnxruntime.quantization.quantize")


BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
MODEL_ROOT = BASE_DIR / "models"
FP32_ROOT = MODEL_ROOT / "fp32"
INT8_ROOT = MODEL_ROOT / "int8"
REPORT_ROOT = BASE_DIR / "reports"
TMP_ROOT = BASE_DIR / "tmp" / "ort_quantization"

DEFAULT_CALIBRATION_DATA = BASE_DIR / "data" / "calibration" / "arcface_crops"
DEFAULT_VALIDATION_DATA = BASE_DIR / "data" / "school_students"
DEFAULT_INT8_MODEL = INT8_ROOT / "arcface_r50_static_percentile_int8.onnx"
DEFAULT_REPORT = REPORT_ROOT / "arcface_static_percentile_validation_report.md"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# =============================================================================
# WINDOWS FILE-LOCK PATCH
# =============================================================================

def _is_inferred_model(path):
    stem = path.stem.lower()
    return stem.endswith("-inferred") or stem.endswith("_inferred")


def patched_load_model_with_shape_infer(model_path):
    """Avoid ONNX Runtime's Windows temp-file unlink issue.

    If the caller already passes a shape-inferred model, load it directly. For an
    original FP32 model, create/reuse the sibling "-inferred" model and keep it
    on disk instead of deleting it while Windows may still hold a file handle.
    """

    path = pathlib.Path(model_path)

    if _is_inferred_model(path):
        model = onnx.load(str(path))
        quant_utils.add_infer_metadata(model)
        return model

    inferred_model_path = quant_utils.generate_identified_filename(
        path,
        "-inferred",
    )

    source_is_newer = (
        not inferred_model_path.exists()
        or path.stat().st_mtime > inferred_model_path.stat().st_mtime
    )

    if source_is_newer:
        onnx.shape_inference.infer_shapes_path(
            str(path),
            str(inferred_model_path),
        )

    model = onnx.load(str(inferred_model_path))
    quant_utils.add_infer_metadata(model)
    return model


quant_utils.load_model_with_shape_infer = patched_load_model_with_shape_infer
quantize_module.load_model_with_shape_infer = patched_load_model_with_shape_infer
calibrate_module.load_model_with_shape_infer = patched_load_model_with_shape_infer


# =============================================================================
# PATHS AND IMAGE IO
# =============================================================================

def resolve_default_fp32_model():
    candidates = [
        FP32_ROOT / "w600k_r50_inferred.onnx",
        FP32_ROOT / "w600k_r50-inferred.onnx",
        FP32_ROOT / "w600k_r50.onnx",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "ArcFace FP32 model not found. Expected one of: "
        + ", ".join(str(path) for path in candidates)
    )


def validate_arcface_image(img):
    width, height = img.size

    if width < 50 or height < 50:
        return False

    arr = np.array(img)
    return float(arr.mean()) >= 10.0


def collect_images(dataset_path, *, shuffle=True, seed=42):
    dataset_path = pathlib.Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Image folder not found: {dataset_path}")

    valid_images = []
    skipped = 0

    for root, _, files in os.walk(dataset_path):
        for file_name in files:
            path = pathlib.Path(root) / file_name

            if path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            try:
                with Image.open(path) as img:
                    rgb = img.convert("RGB")
                    if validate_arcface_image(rgb):
                        valid_images.append(path)
                    else:
                        skipped += 1
            except Exception:
                skipped += 1

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(valid_images)
    else:
        valid_images = sorted(valid_images)

    print(f"\nDataset: {dataset_path}")
    print(f"Valid images: {len(valid_images)}")
    print(f"Skipped: {skipped}")

    if not valid_images:
        raise RuntimeError(f"No valid images found in {dataset_path}")

    return valid_images


def preprocess_arcface(img_path):
    with Image.open(img_path) as img:
        img = img.convert("RGB").resize((112, 112), Image.BILINEAR)
        arr = np.array(img).astype(np.float32)

    arr = (arr - 127.5) / 127.5
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


class ArcFaceCalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths, input_name):
        self.image_paths = list(image_paths)
        self.input_name = input_name
        self.index = 0

    def get_next(self):
        if self.index >= len(self.image_paths):
            return None

        img_path = self.image_paths[self.index]
        self.index += 1

        return {self.input_name: preprocess_arcface(img_path)}

    def rewind(self):
        self.index = 0


# =============================================================================
# MODEL EXECUTION
# =============================================================================

def create_session(model_path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def inspect_model(model_path):
    print("\n" + "=" * 80)
    print(f"INSPECTING MODEL: {model_path}")
    print("=" * 80)

    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    print("[OK] ONNX graph validation successful")

    session = create_session(model_path)

    print("\nINPUTS:")
    for inp in session.get_inputs():
        print(f"  Name  : {inp.name}")
        print(f"  Shape : {inp.shape}")
        print(f"  Type  : {inp.type}")

    print("\nOUTPUTS:")
    for out in session.get_outputs():
        print(f"  Name  : {out.name}")
        print(f"  Shape : {out.shape}")
        print(f"  Type  : {out.type}")

    return session


def run_embedding(session, tensor):
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: tensor})[0].reshape(-1)


def cosine_similarity(vec_a, vec_b):
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def normalized(vec):
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def percentile(values, q):
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), q))


# =============================================================================
# VALIDATION
# =============================================================================

def parse_identity(path):
    stem = pathlib.Path(path).stem

    if "-" in stem:
        return stem.rsplit("-", 1)[0]

    if "_" in stem:
        return stem.rsplit("_", 1)[0]

    return None


def best_accuracy_threshold(scores, labels):
    if not scores:
        return None, 0.0

    thresholds = sorted(set(float(score) for score in scores))
    thresholds = [thresholds[0] - 1e-6] + thresholds + [thresholds[-1] + 1e-6]

    best_threshold = thresholds[0]
    best_accuracy = -1.0

    for threshold in thresholds:
        predictions = [score >= threshold for score in scores]
        correct = sum(pred == label for pred, label in zip(predictions, labels))
        accuracy = correct / len(labels)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    return best_threshold, float(best_accuracy)


def pairwise_validation(image_paths, fp32_embeddings, int8_embeddings):
    labels_by_image = [parse_identity(path) for path in image_paths]

    if any(label is None for label in labels_by_image):
        return None

    if len(set(labels_by_image)) < 2:
        return None

    fp32_scores = []
    int8_scores = []
    same_identity = []

    for i, j in itertools.combinations(range(len(image_paths)), 2):
        fp32_score = cosine_similarity(
            normalized(fp32_embeddings[i]),
            normalized(fp32_embeddings[j]),
        )
        int8_score = cosine_similarity(
            normalized(int8_embeddings[i]),
            normalized(int8_embeddings[j]),
        )

        fp32_scores.append(fp32_score)
        int8_scores.append(int8_score)
        same_identity.append(labels_by_image[i] == labels_by_image[j])

    threshold, fp32_accuracy = best_accuracy_threshold(fp32_scores, same_identity)

    if threshold is None:
        return None

    int8_predictions = [score >= threshold for score in int8_scores]
    fp32_predictions = [score >= threshold for score in fp32_scores]

    int8_correct = sum(
        pred == label for pred, label in zip(int8_predictions, same_identity)
    )
    agreement = sum(
        left == right for left, right in zip(fp32_predictions, int8_predictions)
    )

    drift = [
        abs(fp32_score - int8_score)
        for fp32_score, int8_score in zip(fp32_scores, int8_scores)
    ]

    return {
        "pairs": len(same_identity),
        "threshold": float(threshold),
        "fp32_pair_accuracy": float(fp32_accuracy),
        "int8_pair_accuracy_at_fp32_threshold": float(int8_correct / len(same_identity)),
        "decision_agreement": float(agreement / len(same_identity)),
        "mean_pair_cosine_drift": float(np.mean(drift)),
        "p95_pair_cosine_drift": percentile(drift, 95),
    }


def validate_quantized_model(
    fp32_model,
    int8_model,
    validation_data,
    *,
    validation_samples,
    warmup_runs,
    benchmark_runs,
    seed,
):
    image_paths = collect_images(validation_data, shuffle=True, seed=seed)
    image_paths = image_paths[:validation_samples]

    fp32_session = create_session(fp32_model)
    int8_session = create_session(int8_model)

    warmup_tensor = preprocess_arcface(image_paths[0])
    for _ in range(warmup_runs):
        run_embedding(fp32_session, warmup_tensor)
        run_embedding(int8_session, warmup_tensor)

    same_image_cosines = []
    l2_distances = []
    fp32_latencies = []
    int8_latencies = []
    fp32_embeddings = []
    int8_embeddings = []

    for idx, img_path in enumerate(image_paths, start=1):
        tensor = preprocess_arcface(img_path)

        start = time.perf_counter()
        fp32_embedding = run_embedding(fp32_session, tensor)
        fp32_latencies.append((time.perf_counter() - start) * 1000)

        start = time.perf_counter()
        int8_embedding = run_embedding(int8_session, tensor)
        int8_latencies.append((time.perf_counter() - start) * 1000)

        for _ in range(max(0, benchmark_runs - 1)):
            start = time.perf_counter()
            run_embedding(fp32_session, tensor)
            fp32_latencies.append((time.perf_counter() - start) * 1000)

            start = time.perf_counter()
            run_embedding(int8_session, tensor)
            int8_latencies.append((time.perf_counter() - start) * 1000)

        fp32_embeddings.append(fp32_embedding)
        int8_embeddings.append(int8_embedding)

        same_image_cosines.append(cosine_similarity(fp32_embedding, int8_embedding))
        l2_distances.append(float(np.linalg.norm(fp32_embedding - int8_embedding)))

        print(f"[{idx}/{len(image_paths)}] validated {img_path.name}")

    fp32_mean_latency = float(np.mean(fp32_latencies))
    int8_mean_latency = float(np.mean(int8_latencies))

    results = {
        "validation_images": len(image_paths),
        "same_image_cosine_mean": float(np.mean(same_image_cosines)),
        "same_image_cosine_min": float(np.min(same_image_cosines)),
        "same_image_cosine_p05": percentile(same_image_cosines, 5),
        "l2_distance_mean": float(np.mean(l2_distances)),
        "fp32_latency_mean_ms": fp32_mean_latency,
        "fp32_latency_p95_ms": percentile(fp32_latencies, 95),
        "int8_latency_mean_ms": int8_mean_latency,
        "int8_latency_p95_ms": percentile(int8_latencies, 95),
        "latency_speedup": (
            fp32_mean_latency / int8_mean_latency
            if int8_mean_latency > 0
            else 0.0
        ),
        "pairwise": pairwise_validation(image_paths, fp32_embeddings, int8_embeddings),
    }

    return results


def production_status(results):
    cosine_mean = results["same_image_cosine_mean"]
    speedup = results["latency_speedup"]

    if cosine_mean >= 0.99 and speedup >= 1.0:
        return "EXCELLENT"

    if cosine_mean >= 0.985 and speedup >= 1.0:
        return "PRODUCTION SAFE"

    if cosine_mean >= 0.97:
        return "ACCEPTABLE ACCURACY, CHECK LATENCY"

    return "REVIEW REQUIRED"


def write_report(report_path, *, args, fp32_model, int8_model, quant_seconds, results):
    report_path.parent.mkdir(parents=True, exist_ok=True)

    fp32_size_mb = fp32_model.stat().st_size / (1024 * 1024)
    int8_size_mb = int8_model.stat().st_size / (1024 * 1024)
    reduction = ((fp32_size_mb - int8_size_mb) / fp32_size_mb) * 100

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("# ArcFace Static Percentile INT8 Report\n\n")
        file.write("## Model Paths\n\n")
        file.write(f"- FP32 model: `{fp32_model}`\n")
        file.write(f"- INT8 model: `{int8_model}`\n")
        file.write(f"- Calibration data: `{args.calibration_data}`\n")
        file.write(f"- Validation data: `{args.validation_data}`\n\n")

        file.write("## Quantization\n\n")
        file.write("- Method: Static INT8 Percentile calibration\n")
        file.write(f"- Percentile: {args.percentile}\n")
        file.write(f"- Per-channel weights: {args.per_channel}\n")
        file.write(f"- Calibration samples: {args.calibration_samples}\n")
        file.write(f"- Quantization time: {quant_seconds:.2f} sec\n")
        file.write(f"- FP32 size: {fp32_size_mb:.2f} MB\n")
        file.write(f"- INT8 size: {int8_size_mb:.2f} MB\n")
        file.write(f"- Size reduction: {reduction:.2f}%\n\n")

        file.write("## FP32 vs INT8 Validation\n\n")
        file.write(f"- Validation images: {results['validation_images']}\n")
        file.write(
            f"- Same-image cosine mean: "
            f"{results['same_image_cosine_mean']:.6f}\n"
        )
        file.write(
            f"- Same-image cosine p05/min: "
            f"{results['same_image_cosine_p05']:.6f} / "
            f"{results['same_image_cosine_min']:.6f}\n"
        )
        file.write(f"- Embedding L2 mean: {results['l2_distance_mean']:.6f}\n")
        file.write(
            f"- FP32 latency mean/p95: "
            f"{results['fp32_latency_mean_ms']:.2f} / "
            f"{results['fp32_latency_p95_ms']:.2f} ms\n"
        )
        file.write(
            f"- INT8 latency mean/p95: "
            f"{results['int8_latency_mean_ms']:.2f} / "
            f"{results['int8_latency_p95_ms']:.2f} ms\n"
        )
        file.write(f"- Mean latency speedup: {results['latency_speedup']:.2f}x\n")
        file.write(f"- Assessment: {production_status(results)}\n\n")

        if results["pairwise"]:
            pairwise = results["pairwise"]
            file.write("## Label Pair Check\n\n")
            file.write(f"- Pairs checked: {pairwise['pairs']}\n")
            file.write(f"- FP32 best threshold: {pairwise['threshold']:.6f}\n")
            file.write(
                f"- FP32 pair accuracy: "
                f"{pairwise['fp32_pair_accuracy']:.4f}\n"
            )
            file.write(
                f"- INT8 pair accuracy at FP32 threshold: "
                f"{pairwise['int8_pair_accuracy_at_fp32_threshold']:.4f}\n"
            )
            file.write(
                f"- FP32/INT8 decision agreement: "
                f"{pairwise['decision_agreement']:.4f}\n"
            )
            file.write(
                f"- Pair cosine drift mean/p95: "
                f"{pairwise['mean_pair_cosine_drift']:.6f} / "
                f"{pairwise['p95_pair_cosine_drift']:.6f}\n\n"
            )

        file.write("## Recommendation\n\n")
        file.write(
            "Deploy this INT8 model only if the assessment is PRODUCTION SAFE "
            "or better on a larger school CCTV validation set.\n"
        )


# =============================================================================
# QUANTIZATION
# =============================================================================

def quantize_arcface(args, fp32_model, int8_model):
    print("\n" + "=" * 80)
    print("STARTING STATIC INT8 QUANTIZATION: ArcFace-R50")
    print("=" * 80)

    image_paths = collect_images(
        args.calibration_data,
        shuffle=True,
        seed=args.seed,
    )
    calibration_paths = image_paths[: args.calibration_samples]

    print(f"\nCalibration samples used: {len(calibration_paths)}")

    session = inspect_model(fp32_model)
    input_name = session.get_inputs()[0].name
    print(f"\nDetected input name: {input_name}")

    del session
    gc.collect()
    time.sleep(0.5)

    reader = ArcFaceCalibrationReader(calibration_paths, input_name)

    int8_model.parent.mkdir(parents=True, exist_ok=True)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(TMP_ROOT)
    os.environ["TEMP"] = str(TMP_ROOT)
    os.environ["TMPDIR"] = str(TMP_ROOT)
    tempfile.tempdir = str(TMP_ROOT)

    class WorkspaceTemporaryDirectory:
        def __init__(self, suffix=None, prefix=None, dir=None, ignore_cleanup_errors=False):
            del suffix, dir, ignore_cleanup_errors
            name = f"{prefix or 'tmp'}{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
            self.name = str(TMP_ROOT / name)
            pathlib.Path(self.name).mkdir(parents=True, exist_ok=False)

        def __enter__(self):
            return self.name

        def __exit__(self, exc_type, exc, traceback):
            # Keep calibration scratch files on disk to avoid Windows file-lock cleanup failures.
            return False

        def cleanup(self):
            return None

    tempfile.TemporaryDirectory = WorkspaceTemporaryDirectory

    start = time.perf_counter()

    quantize_static(
        model_input=str(fp32_model),
        model_output=str(int8_model),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Percentile,
        per_channel=args.per_channel,
        reduce_range=False,
        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
            "CalibPercentile": args.percentile,
            "ForceQuantizeNoInputCheck": False,
        },
    )

    elapsed = time.perf_counter() - start

    print("\n[OK] Static Percentile INT8 quantization completed")
    print(f"Output: {int8_model}")
    print(f"Elapsed time: {elapsed:.2f} sec")

    return elapsed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantize ArcFace-R50 to static INT8 with percentile calibration.",
    )
    parser.add_argument("--fp32", type=pathlib.Path, default=None)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_INT8_MODEL)
    parser.add_argument(
        "--calibration-data",
        type=pathlib.Path,
        default=DEFAULT_CALIBRATION_DATA,
    )
    parser.add_argument(
        "--validation-data",
        type=pathlib.Path,
        default=DEFAULT_VALIDATION_DATA,
    )
    parser.add_argument("--report", type=pathlib.Path, default=DEFAULT_REPORT)
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--validation-samples", type=int, default=20)
    parser.add_argument("--percentile", type=float, default=99.99)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--benchmark-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--per-channel",
        action="store_true",
        help="Enable per-channel weight quantization. Disabled by default because ONNX Runtime 1.26 can fail on this ArcFace Conv graph in QOperator format.",
    )
    parser.add_argument("--skip-validation", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    fp32_model = args.fp32 or resolve_default_fp32_model()
    int8_model = args.output

    if not fp32_model.exists():
        raise FileNotFoundError(f"FP32 model not found: {fp32_model}")

    print("\nResolved paths")
    print(f"FP32 model: {fp32_model}")
    print(f"INT8 output: {int8_model}")
    print(f"Calibration folder: {args.calibration_data}")
    print(f"Validation folder: {args.validation_data}")

    quant_seconds = quantize_arcface(args, fp32_model, int8_model)

    if args.skip_validation:
        print("\nValidation skipped by request.")
        return

    print("\n" + "=" * 80)
    print("VALIDATING FP32 VS STATIC PERCENTILE INT8")
    print("=" * 80)

    results = validate_quantized_model(
        fp32_model,
        int8_model,
        args.validation_data,
        validation_samples=args.validation_samples,
        warmup_runs=args.warmup_runs,
        benchmark_runs=args.benchmark_runs,
        seed=args.seed,
    )

    write_report(
        args.report,
        args=args,
        fp32_model=fp32_model,
        int8_model=int8_model,
        quant_seconds=quant_seconds,
        results=results,
    )

    print("\n" + "=" * 80)
    print("ARCFACE STATIC PERCENTILE INT8 QUANTIZATION FINISHED")
    print("=" * 80)
    print(f"Same-image cosine mean: {results['same_image_cosine_mean']:.6f}")
    print(f"Latency speedup: {results['latency_speedup']:.2f}x")
    print(f"Assessment: {production_status(results)}")
    print(f"Report saved to: {args.report}")


if __name__ == "__main__":
    main()
