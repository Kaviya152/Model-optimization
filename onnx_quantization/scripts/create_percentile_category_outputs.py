#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Create ordered Excel/CSV outputs and category visualizations for the percentile
ArcFace school-student cosine results.
"""

import csv
import html
import pathlib
import statistics
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape


BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "reports"
INPUT_CSV = REPORT_DIR / "school_student_percentile_pairwise_cosine.csv"

ORDERED_CSV = REPORT_DIR / "school_student_percentile_pairwise_cosine_ordered.csv"
WORKBOOK = REPORT_DIR / "school_student_percentile_ordered_results.xlsx"
SVG_PATH = REPORT_DIR / "school_student_percentile_category_visualization.svg"
HTML_PATH = REPORT_DIR / "school_student_percentile_category_dashboard.html"

CATEGORY_ORDER = [
    "same_student_different_view",
    "girl_vs_boy",
    "different_girl_students",
    "different_boy_students",
]

CATEGORY_LABELS = {
    "same_student_different_view": "Same student, different views",
    "girl_vs_boy": "Girl vs boy",
    "different_girl_students": "Different girl students",
    "different_boy_students": "Different boy students",
}

CATEGORY_COLORS = {
    "same_student_different_view": "#1f766d",
    "girl_vs_boy": "#b45309",
    "different_girl_students": "#8f3f71",
    "different_boy_students": "#2f5f9f",
}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        row["cosine_similarity"] = float(row["cosine_similarity"])
        row["category_order"] = CATEGORY_ORDER.index(row["category"])

    return rows


def ordered_rows(rows):
    return sorted(
        rows,
        key=lambda row: (
            row["category_order"],
            -row["cosine_similarity"],
            row["identity_1"],
            row["identity_2"],
            row["image_1"],
            row["image_2"],
        ),
    )


def summarize(rows):
    summary = []

    for category in CATEGORY_ORDER:
        values = [
            row["cosine_similarity"]
            for row in rows
            if row["category"] == category
        ]
        if not values:
            continue

        summary.append(
            {
                "category": category,
                "label": CATEGORY_LABELS[category],
                "count": len(values),
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
            }
        )

    return summary


def write_ordered_csv(path, rows):
    fieldnames = [
        "category",
        "image_1",
        "identity_1",
        "gender_1",
        "view_1",
        "image_2",
        "identity_2",
        "gender_2",
        "view_2",
        "same_student",
        "cosine_similarity",
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = {field: row[field] for field in fieldnames}
            output["cosine_similarity"] = f"{row['cosine_similarity']:.8f}"
            writer.writerow(output)


def excel_column_name(index):
    name = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def cell_xml(row_index, col_index, value):
    ref = f"{excel_column_name(col_index)}{row_index + 1}"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f'<c r="{ref}"><v>{value}</v></c>'

    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def sheet_xml(table):
    rows_xml = []
    for row_index, row in enumerate(table):
        cells = "".join(
            cell_xml(row_index, col_index, value)
            for col_index, value in enumerate(row)
        )
        rows_xml.append(f'<row r="{row_index + 1}">{cells}</row>')

    max_col = excel_column_name(max(len(row) for row in table) - 1)
    max_row = len(table)

    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:{max_col}{max_row}"/>
  <sheetViews><sheetView workbookViewId="0"/></sheetViews>
  <sheetFormatPr defaultRowHeight="15"/>
  <sheetData>
    {''.join(rows_xml)}
  </sheetData>
</worksheet>'''


def make_pair_table(rows):
    headers = [
        "category",
        "image_1",
        "identity_1",
        "gender_1",
        "view_1",
        "image_2",
        "identity_2",
        "gender_2",
        "view_2",
        "same_student",
        "cosine_similarity",
    ]

    table = [headers]
    for row in rows:
        table.append(
            [
                row["category"],
                row["image_1"],
                row["identity_1"],
                row["gender_1"],
                row["view_1"],
                row["image_2"],
                row["identity_2"],
                row["gender_2"],
                row["view_2"],
                row["same_student"],
                round(row["cosine_similarity"], 8),
            ]
        )
    return table


def write_xlsx(path, summary, rows):
    sheets = [
        (
            "Summary",
            [
                ["School Student Percentile Model Category Summary"],
                ["Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                [],
                ["category_order", "category", "count", "mean", "min", "max"],
            ]
            + [
                [
                    index + 1,
                    item["category"],
                    item["count"],
                    round(item["mean"], 8),
                    round(item["min"], 8),
                    round(item["max"], 8),
                ]
                for index, item in enumerate(summary)
            ],
        ),
        ("Ordered_Pairwise", make_pair_table(rows)),
        (
            "Same_Student",
            make_pair_table([row for row in rows if row["category"] == "same_student_different_view"]),
        ),
        (
            "Girl_vs_Boy",
            make_pair_table([row for row in rows if row["category"] == "girl_vs_boy"]),
        ),
        (
            "Different_Girls",
            make_pair_table([row for row in rows if row["category"] == "different_girl_students"]),
        ),
        (
            "Different_Boys",
            make_pair_table([row for row in rows if row["category"] == "different_boy_students"]),
        ),
    ]

    content_types = ['''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
''']
    for index, _ in enumerate(sheets, start=1):
        content_types.append(
            f'  <Override PartName="/xl/worksheets/sheet{index}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>\n'
        )
    content_types.append("</Types>")

    workbook_sheets = []
    workbook_rels = []
    for index, (name, _) in enumerate(sheets, start=1):
        workbook_sheets.append(
            f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>'
        )
        workbook_rels.append(
            f'<Relationship Id="rId{index}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{index}.xml"/>'
        )

    workbook_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>{''.join(workbook_sheets)}</sheets>
</workbook>'''

    rels_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>'''

    workbook_rels_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {''.join(workbook_rels)}
</Relationships>'''

    core_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:dcmitype="http://purl.org/dc/dcmitype/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:creator>Codex</dc:creator>
  <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{datetime.utcnow().isoformat()}Z</dcterms:created>
</cp:coreProperties>'''

    app_xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
  xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Codex</Application>
</Properties>'''

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "".join(content_types))
        archive.writestr("_rels/.rels", rels_xml)
        archive.writestr("docProps/core.xml", core_xml)
        archive.writestr("docProps/app.xml", app_xml)
        archive.writestr("xl/workbook.xml", workbook_xml)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        for index, (_, table) in enumerate(sheets, start=1):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", sheet_xml(table))


def sparkline_points(values, x, y, width, height):
    if not values:
        return ""

    values = sorted(values)
    if len(values) == 1:
        return f"{x},{y + height / 2}"

    min_value = min(values)
    max_value = max(values)
    spread = max(max_value - min_value, 1e-9)

    points = []
    for index, value in enumerate(values):
        px = x + (index / (len(values) - 1)) * width
        py = y + height - ((value - min_value) / spread) * height
        points.append(f"{px:.1f},{py:.1f}")

    return " ".join(points)


def write_svg(path, summary, rows):
    width = 1120
    height = 720
    chart_x = 330
    chart_y = 115
    chart_width = 650
    row_height = 120
    max_score = 1.0

    row_groups = []
    for index, item in enumerate(summary):
        category = item["category"]
        y = chart_y + index * row_height
        color = CATEGORY_COLORS[category]
        mean_width = item["mean"] / max_score * chart_width
        min_x = chart_x + item["min"] / max_score * chart_width
        max_x = chart_x + item["max"] / max_score * chart_width
        values = [
            row["cosine_similarity"]
            for row in rows
            if row["category"] == category
        ]
        sparkline = sparkline_points(values, chart_x, y + 62, chart_width, 38)

        row_groups.append(
            f'''
  <text x="36" y="{y + 25}" class="label">{escape(item["label"])}</text>
  <text x="36" y="{y + 50}" class="meta">count {item["count"]} | mean {item["mean"]:.3f} | min {item["min"]:.3f} | max {item["max"]:.3f}</text>
  <rect x="{chart_x}" y="{y + 12}" width="{mean_width:.1f}" height="32" rx="4" fill="{color}"/>
  <line x1="{min_x:.1f}" y1="{y + 7}" x2="{min_x:.1f}" y2="{y + 50}" stroke="#111827" stroke-width="2"/>
  <line x1="{max_x:.1f}" y1="{y + 7}" x2="{max_x:.1f}" y2="{y + 50}" stroke="#111827" stroke-width="2"/>
  <text x="{chart_x + mean_width + 10:.1f}" y="{y + 34}" class="score">{item["mean"]:.3f}</text>
  <polyline points="{sparkline}" fill="none" stroke="{color}" stroke-width="2"/>
'''
        )

    tick_marks = []
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        x = chart_x + tick * chart_width
        tick_marks.append(
            f'''
  <line x1="{x:.1f}" y1="92" x2="{x:.1f}" y2="620" stroke="#e5e7eb"/>
  <text x="{x - 12:.1f}" y="650" class="tick">{tick:.2f}</text>
'''
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 28px Arial, sans-serif; fill: #111827; }}
    .subtitle {{ font: 14px Arial, sans-serif; fill: #4b5563; }}
    .label {{ font: 700 18px Arial, sans-serif; fill: #111827; }}
    .meta {{ font: 13px Arial, sans-serif; fill: #4b5563; }}
    .score {{ font: 700 14px Arial, sans-serif; fill: #111827; }}
    .tick {{ font: 12px Arial, sans-serif; fill: #6b7280; }}
  </style>
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="36" y="46" class="title">Percentile INT8 cosine similarity by category</text>
  <text x="36" y="72" class="subtitle">Bars show mean cosine. Black markers show category min and max. Lines show ordered pair distribution.</text>
  {''.join(tick_marks)}
  {''.join(row_groups)}
  <text x="{chart_x}" y="685" class="subtitle">Cosine similarity scale: lower means farther apart, higher means more similar.</text>
</svg>'''

    path.write_text(svg, encoding="utf-8")


def write_html(path, svg_path, summary):
    table_rows = "\n".join(
        f"<tr><td>{html.escape(item['label'])}</td><td>{item['count']}</td>"
        f"<td>{item['mean']:.6f}</td><td>{item['min']:.6f}</td><td>{item['max']:.6f}</td></tr>"
        for item in summary
    )

    html_doc = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>School Student Percentile Category Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; color: #111827; }}
    img {{ max-width: 100%; border: 1px solid #d1d5db; }}
    table {{ border-collapse: collapse; margin-top: 24px; min-width: 720px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; }}
    th {{ background: #f3f4f6; }}
  </style>
</head>
<body>
  <h1>School Student Percentile Model Category Dashboard</h1>
  <p>Category order: same student, girl vs boy, different girls, different boys.</p>
  <img src="{html.escape(svg_path.name)}" alt="Percentile model category visualization">
  <table>
    <thead><tr><th>Category</th><th>Count</th><th>Mean</th><th>Min</th><th>Max</th></tr></thead>
    <tbody>{table_rows}</tbody>
  </table>
</body>
</html>'''

    path.write_text(html_doc, encoding="utf-8")


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input pairwise CSV not found: {INPUT_CSV}")

    rows = ordered_rows(read_rows(INPUT_CSV))
    summary = summarize(rows)

    write_ordered_csv(ORDERED_CSV, rows)
    write_xlsx(WORKBOOK, summary, rows)
    write_svg(SVG_PATH, summary, rows)
    write_html(HTML_PATH, SVG_PATH, summary)

    print("Created ordered percentile category outputs:")
    print(f"- {ORDERED_CSV}")
    print(f"- {WORKBOOK}")
    print(f"- {SVG_PATH}")
    print(f"- {HTML_PATH}")


if __name__ == "__main__":
    main()
