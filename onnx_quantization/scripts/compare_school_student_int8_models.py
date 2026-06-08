#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Compare school-student cosine results for ArcFace INT8 models."""

import csv
import pathlib
import statistics
from xml.sax.saxutils import escape


BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "reports"

MODELS = [
    {
        "name": "static_percentile_int8",
        "label": "Static percentile INT8",
        "pairs": REPORT_DIR / "school_student_percentile_pairwise_cosine.csv",
        "embeddings": REPORT_DIR / "school_student_percentile_embeddings.csv",
    },
    {
        "name": "static_int8",
        "label": "Static INT8",
        "pairs": REPORT_DIR / "school_student_static_int8_pairwise_cosine.csv",
        "embeddings": REPORT_DIR / "school_student_static_int8_embeddings.csv",
    },
    {
        "name": "dynamic_int8",
        "label": "Dynamic INT8",
        "pairs": REPORT_DIR / "school_student_dynamic_int8_pairwise_cosine.csv",
        "embeddings": REPORT_DIR / "school_student_dynamic_int8_embeddings.csv",
    },
]

CATEGORY_ORDER = [
    "same_student_different_view",
    "girl_vs_boy",
    "different_girl_students",
    "different_boy_students",
]

CATEGORY_LABELS = {
    "same_student_different_view": "Same student",
    "girl_vs_boy": "Girl vs boy",
    "different_girl_students": "Different girls",
    "different_boy_students": "Different boys",
}

COLORS = {
    "static_percentile_int8": "#1f766d",
    "static_int8": "#8f3f71",
    "dynamic_int8": "#2f5f9f",
}


def read_pairs(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        row["cosine_similarity"] = float(row["cosine_similarity"])
        row["same_student"] = row["same_student"].lower() == "true"

    return rows


def read_latency(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    values = [float(row["latency_ms"]) for row in rows]
    return statistics.fmean(values), max(values)


def summary(values):
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def best_threshold(rows):
    thresholds = sorted({row["cosine_similarity"] for row in rows})
    thresholds = [thresholds[0] - 1e-6] + thresholds + [thresholds[-1] + 1e-6]
    best = {"threshold": thresholds[0], "accuracy": -1.0}

    for threshold in thresholds:
        correct = 0
        for row in rows:
            predicted_same = row["cosine_similarity"] >= threshold
            if predicted_same == row["same_student"]:
                correct += 1
        accuracy = correct / len(rows)
        if accuracy > best["accuracy"]:
            best = {"threshold": threshold, "accuracy": accuracy}

    return best


def model_result(model):
    rows = read_pairs(model["pairs"])
    latency_mean, latency_max = read_latency(model["embeddings"])

    same = [row["cosine_similarity"] for row in rows if row["same_student"]]
    different = [row["cosine_similarity"] for row in rows if not row["same_student"]]
    threshold = best_threshold(rows)

    categories = {}
    for category in CATEGORY_ORDER:
        values = [
            row["cosine_similarity"]
            for row in rows
            if row["category"] == category
        ]
        categories[category] = summary(values)

    return {
        **model,
        "rows": rows,
        "latency_mean": latency_mean,
        "latency_max": latency_max,
        "same": summary(same),
        "different": summary(different),
        "categories": categories,
        "threshold": threshold,
        "separation": statistics.fmean(same) - statistics.fmean(different),
    }


def write_csv(path, results):
    fieldnames = [
        "model",
        "mean_latency_ms",
        "same_student_mean",
        "different_student_mean",
        "same_minus_different",
        "best_threshold",
        "pair_accuracy",
        "max_different_student_score",
        "min_same_student_score",
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "model": result["label"],
                    "mean_latency_ms": f"{result['latency_mean']:.4f}",
                    "same_student_mean": f"{result['same']['mean']:.6f}",
                    "different_student_mean": f"{result['different']['mean']:.6f}",
                    "same_minus_different": f"{result['separation']:.6f}",
                    "best_threshold": f"{result['threshold']['threshold']:.6f}",
                    "pair_accuracy": f"{result['threshold']['accuracy']:.4f}",
                    "max_different_student_score": f"{result['different']['max']:.6f}",
                    "min_same_student_score": f"{result['same']['min']:.6f}",
                }
            )


def write_markdown(path, results):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# ArcFace INT8 School Student Comparison\n\n")
        file.write("| Model | Mean latency ms | Same mean | Different mean | Gap | Threshold | Accuracy |\n")
        file.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for result in results:
            file.write(
                f"| {result['label']} | {result['latency_mean']:.2f} | "
                f"{result['same']['mean']:.6f} | {result['different']['mean']:.6f} | "
                f"{result['separation']:.6f} | {result['threshold']['threshold']:.6f} | "
                f"{result['threshold']['accuracy']:.4f} |\n"
            )

        file.write("\n## Category Means\n\n")
        file.write("| Category | Static percentile | Static INT8 | Dynamic INT8 |\n")
        file.write("|---|---:|---:|---:|\n")
        for category in CATEGORY_ORDER:
            file.write(
                f"| {CATEGORY_LABELS[category]} | "
                f"{results[0]['categories'][category]['mean']:.6f} | "
                f"{results[1]['categories'][category]['mean']:.6f} | "
                f"{results[2]['categories'][category]['mean']:.6f} |\n"
            )

        file.write("\n## Read This Carefully\n\n")
        file.write(
            "The percentile model is the best of these three on this folder because it has "
            "the highest pair accuracy and lowest latency. It is still not a clean "
            "recognition model: the minimum same-student score is below some "
            "different-student scores, so side/up-view images remain risky.\n"
        )


def write_svg(path, results):
    width = 1180
    height = 760
    chart_x = 260
    chart_y = 130
    chart_width = 760
    row_height = 120
    bar_height = 18

    category_rows = []
    for category_index, category in enumerate(CATEGORY_ORDER):
        y = chart_y + category_index * row_height
        category_rows.append(
            f'<text x="34" y="{y + 32}" class="category">{escape(CATEGORY_LABELS[category])}</text>'
        )
        for model_index, result in enumerate(results):
            value = result["categories"][category]["mean"]
            x_width = value * chart_width
            bar_y = y + 10 + model_index * 28
            category_rows.append(
                f'''
  <rect x="{chart_x}" y="{bar_y}" width="{x_width:.1f}" height="{bar_height}" rx="4" fill="{COLORS[result["name"]]}"/>
  <text x="{chart_x + x_width + 8:.1f}" y="{bar_y + 14}" class="score">{value:.3f}</text>
'''
            )

    ticks = []
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        x = chart_x + tick * chart_width
        ticks.append(
            f'''
  <line x1="{x:.1f}" y1="100" x2="{x:.1f}" y2="610" stroke="#e5e7eb"/>
  <text x="{x - 12:.1f}" y="636" class="tick">{tick:.2f}</text>
'''
        )

    legend = []
    for index, result in enumerate(results):
        x = 34 + index * 260
        legend.append(
            f'''
  <rect x="{x}" y="680" width="20" height="14" rx="3" fill="{COLORS[result["name"]]}"/>
  <text x="{x + 28}" y="693" class="legend">{escape(result["label"])}</text>
'''
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 27px Arial, sans-serif; fill: #111827; }}
    .subtitle {{ font: 14px Arial, sans-serif; fill: #4b5563; }}
    .category {{ font: 700 17px Arial, sans-serif; fill: #111827; }}
    .score {{ font: 700 13px Arial, sans-serif; fill: #111827; }}
    .tick {{ font: 12px Arial, sans-serif; fill: #6b7280; }}
    .legend {{ font: 14px Arial, sans-serif; fill: #111827; }}
  </style>
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="34" y="44" class="title">ArcFace INT8 model comparison on school student pairs</text>
  <text x="34" y="70" class="subtitle">Bars show mean cosine similarity by category. A good recognizer should keep same-student high and different-student low.</text>
  {''.join(ticks)}
  {''.join(category_rows)}
  <text x="34" y="650" class="subtitle">Static percentile is fastest and has the best pair accuracy here, but category overlap remains visible.</text>
  {''.join(legend)}
</svg>'''
    path.write_text(svg, encoding="utf-8")


def main():
    results = [model_result(model) for model in MODELS]

    write_csv(REPORT_DIR / "school_student_int8_model_comparison.csv", results)
    write_markdown(REPORT_DIR / "school_student_int8_model_comparison.md", results)
    write_svg(REPORT_DIR / "school_student_int8_model_comparison.svg", results)

    print("Created model comparison outputs:")
    print(REPORT_DIR / "school_student_int8_model_comparison.csv")
    print(REPORT_DIR / "school_student_int8_model_comparison.md")
    print(REPORT_DIR / "school_student_int8_model_comparison.svg")


if __name__ == "__main__":
    main()
