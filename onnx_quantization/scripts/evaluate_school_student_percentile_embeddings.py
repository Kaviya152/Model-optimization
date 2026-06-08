#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Evaluate the static percentile ArcFace INT8 model on the school student folder.

The script:
    1. Creates one normalized embedding per image.
    2. Saves all embedding vectors to CSV.
    3. Computes cosine similarity for every image pair.
    4. Summarizes same-student, same-gender different-student, and
       girl-vs-boy comparisons.
"""

import argparse
import csv
import itertools
import pathlib
import re
import statistics
import time

import numpy as np
import onnxruntime as ort
from PIL import Image


BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DATASET = BASE_DIR / "data" / "school_students"
DEFAULT_MODEL = BASE_DIR / "models" / "int8" / "arcface_r50_static_int8.onnx"
DEFAULT_REPORT_DIR = BASE_DIR / "reports"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NAME_PATTERN = re.compile(r"^(?P<identity>[AB]\d+)-(?P<view>\d+)$", re.IGNORECASE)


def parse_student_name(image_path):
    match = NAME_PATTERN.match(image_path.stem)
    if not match:
        raise ValueError(
            f"Image name must look like A0-1.jpg or B2-3.jpg: {image_path.name}"
        )

    identity = match.group("identity").upper()
    gender = "girl" if identity.startswith("A") else "boy"
    view = int(match.group("view"))

    return {
        "image": image_path.name,
        "identity": identity,
        "gender": gender,
        "view": view,
    }


def collect_images(dataset_dir):
    dataset_dir = pathlib.Path(dataset_dir)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}")

    images = [
        path
        for path in dataset_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    ]

    images = sorted(images, key=lambda path: (parse_student_name(path)["identity"], parse_student_name(path)["view"]))

    if not images:
        raise RuntimeError(f"No images found in {dataset_dir}")

    return images


def create_session(model_path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def preprocess_arcface(image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((112, 112), Image.BILINEAR)
        tensor = np.asarray(image, dtype=np.float32)

    tensor = (tensor - 127.5) / 127.5
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    return tensor


def normalize_embedding(embedding):
    embedding = embedding.reshape(-1).astype(np.float32)
    norm = np.linalg.norm(embedding)

    if norm == 0:
        raise RuntimeError("Model returned a zero embedding; cosine similarity is invalid.")

    return embedding / norm


def cosine_similarity(left, right):
    return float(np.dot(left, right))


def create_embeddings(model_path, image_paths):
    session = create_session(model_path)
    input_name = session.get_inputs()[0].name

    embeddings = []
    latencies = []

    for index, image_path in enumerate(image_paths, start=1):
        metadata = parse_student_name(image_path)
        tensor = preprocess_arcface(image_path)

        start = time.perf_counter()
        output = session.run(None, {input_name: tensor})[0]
        latency_ms = (time.perf_counter() - start) * 1000

        embedding = normalize_embedding(output)

        embeddings.append(
            {
                **metadata,
                "path": str(image_path),
                "embedding": embedding,
                "latency_ms": latency_ms,
            }
        )
        latencies.append(latency_ms)

        print(
            f"[{index}/{len(image_paths)}] {image_path.name} "
            f"identity={metadata['identity']} view={metadata['view']} "
            f"latency={latency_ms:.2f} ms"
        )

    return embeddings, latencies


def pair_category(left, right):
    if left["identity"] == right["identity"]:
        return "same_student_different_view"

    if left["gender"] == right["gender"]:
        return f"different_{left['gender']}_students"

    return "girl_vs_boy"


def build_pairwise_results(embeddings):
    rows = []

    for left, right in itertools.combinations(embeddings, 2):
        cosine = cosine_similarity(left["embedding"], right["embedding"])

        rows.append(
            {
                "image_1": left["image"],
                "identity_1": left["identity"],
                "gender_1": left["gender"],
                "view_1": left["view"],
                "image_2": right["image"],
                "identity_2": right["identity"],
                "gender_2": right["gender"],
                "view_2": right["view"],
                "category": pair_category(left, right),
                "same_student": left["identity"] == right["identity"],
                "cosine_similarity": cosine,
            }
        )

    return sorted(rows, key=lambda row: row["cosine_similarity"], reverse=True)


def summarize(values):
    if not values:
        return None

    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def best_threshold(pair_rows):
    thresholds = sorted({row["cosine_similarity"] for row in pair_rows})
    if not thresholds:
        return None

    thresholds = [thresholds[0] - 1e-6] + thresholds + [thresholds[-1] + 1e-6]
    best = {"threshold": thresholds[0], "accuracy": -1.0}

    for threshold in thresholds:
        correct = 0
        for row in pair_rows:
            predicted_same = row["cosine_similarity"] >= threshold
            if predicted_same == row["same_student"]:
                correct += 1

        accuracy = correct / len(pair_rows)
        if accuracy > best["accuracy"]:
            best = {"threshold": float(threshold), "accuracy": float(accuracy)}

    return best


def write_embeddings_csv(path, embeddings):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["image", "identity", "gender", "view", "latency_ms"]
            + [f"e_{index:03d}" for index in range(len(embeddings[0]["embedding"]))]
        )

        for row in embeddings:
            writer.writerow(
                [
                    row["image"],
                    row["identity"],
                    row["gender"],
                    row["view"],
                    f"{row['latency_ms']:.6f}",
                ]
                + [f"{value:.8f}" for value in row["embedding"]]
            )


def write_pairs_csv(path, pair_rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_1",
        "identity_1",
        "gender_1",
        "view_1",
        "image_2",
        "identity_2",
        "gender_2",
        "view_2",
        "category",
        "same_student",
        "cosine_similarity",
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in pair_rows:
            output = dict(row)
            output["cosine_similarity"] = f"{row['cosine_similarity']:.8f}"
            writer.writerow(output)


def format_summary(label, summary):
    if summary is None:
        return f"- {label}: no pairs\n"

    return (
        f"- {label}: count={summary['count']}, "
        f"mean={summary['mean']:.6f}, "
        f"min={summary['min']:.6f}, "
        f"max={summary['max']:.6f}\n"
    )


def write_report(path, *, model_path, dataset_dir, embeddings, pair_rows, latencies):
    path.parent.mkdir(parents=True, exist_ok=True)

    categories = {}
    for row in pair_rows:
        categories.setdefault(row["category"], []).append(row["cosine_similarity"])

    threshold = best_threshold(pair_rows)
    same_student = [row for row in pair_rows if row["same_student"]]
    different_student = [row for row in pair_rows if not row["same_student"]]

    with open(path, "w", encoding="utf-8") as file:
        file.write("# School Student Percentile INT8 Embedding Test\n\n")
        file.write(f"- Model: `{model_path}`\n")
        file.write(f"- Dataset: `{dataset_dir}`\n")
        file.write(f"- Images: {len(embeddings)}\n")
        file.write(f"- Pair combinations: {len(pair_rows)}\n")
        file.write(f"- Mean embedding latency: {statistics.fmean(latencies):.2f} ms\n")
        file.write(f"- Max embedding latency: {max(latencies):.2f} ms\n\n")

        file.write("## Cosine Similarity Summary\n\n")
        file.write(format_summary("same student, different views", summarize([row["cosine_similarity"] for row in same_student])))
        file.write(format_summary("different students", summarize([row["cosine_similarity"] for row in different_student])))
        file.write(format_summary("different girl students", summarize(categories.get("different_girl_students", []))))
        file.write(format_summary("different boy students", summarize(categories.get("different_boy_students", []))))
        file.write(format_summary("girl vs boy", summarize(categories.get("girl_vs_boy", []))))

        if threshold:
            file.write("\n## Best Same/Different Threshold\n\n")
            file.write(f"- Threshold: {threshold['threshold']:.6f}\n")
            file.write(f"- Pair classification accuracy: {threshold['accuracy']:.4f}\n")

        file.write("\n## Same Student View Matches\n\n")
        for row in sorted(same_student, key=lambda item: (item["identity_1"], item["view_1"], item["view_2"])):
            file.write(
                f"- {row['image_1']} vs {row['image_2']}: "
                f"{row['cosine_similarity']:.6f}\n"
            )

        file.write("\n## Top Different-Student Similarities\n\n")
        for row in sorted(different_student, key=lambda item: item["cosine_similarity"], reverse=True)[:10]:
            file.write(
                f"- {row['image_1']} vs {row['image_2']} "
                f"({row['category']}): {row['cosine_similarity']:.6f}\n"
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate normalized embeddings and cosine pair tests for school_students.",
    )
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=pathlib.Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--embeddings-csv",
        type=pathlib.Path,
        default=DEFAULT_REPORT_DIR / "school_student_embeddings_static_int8.csv",
    )
    parser.add_argument(
        "--pairs-csv",
        type=pathlib.Path,
        default=DEFAULT_REPORT_DIR / "school_student_pairwise_static_int8.csv",
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        default=DEFAULT_REPORT_DIR / "school_student_pairwise_static_int8_report.md",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    image_paths = collect_images(args.dataset)

    print(f"\nModel: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Images found: {len(image_paths)}\n")

    embeddings, latencies = create_embeddings(args.model, image_paths)
    pair_rows = build_pairwise_results(embeddings)

    write_embeddings_csv(args.embeddings_csv, embeddings)
    write_pairs_csv(args.pairs_csv, pair_rows)
    write_report(
        args.report,
        model_path=args.model,
        dataset_dir=args.dataset,
        embeddings=embeddings,
        pair_rows=pair_rows,
        latencies=latencies,
    )

    threshold = best_threshold(pair_rows)
    same_summary = summarize(
        [row["cosine_similarity"] for row in pair_rows if row["same_student"]]
    )
    diff_summary = summarize(
        [row["cosine_similarity"] for row in pair_rows if not row["same_student"]]
    )

    print("\nCompleted school student cosine test")
    print(f"Embeddings CSV: {args.embeddings_csv}")
    print(f"Pairwise CSV: {args.pairs_csv}")
    print(f"Report: {args.report}")
    print(
        f"Same-student mean cosine: "
        f"{same_summary['mean']:.6f} over {same_summary['count']} pairs"
    )
    print(
        f"Different-student mean cosine: "
        f"{diff_summary['mean']:.6f} over {diff_summary['count']} pairs"
    )
    print(
        f"Best threshold: {threshold['threshold']:.6f}, "
        f"pair accuracy: {threshold['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
