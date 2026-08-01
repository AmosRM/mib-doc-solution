#!/usr/bin/env python3
"""Development-only RapidOCR all-page diagnostic benchmark."""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mib_pipeline.extraction.baseline import ALL_FLAGS
from mib_pipeline.extraction.risk import extract_risk_spatial_candidates, visible_case_ids_on_page
from mib_pipeline.ocr.rapidocr_adapter import read_risk_variant
from mib_pipeline.ocr.risk_preprocess import RiskImageVariant
from mib_pipeline.pdf.liteparse_adapter import extract_document_spans
from mib_pipeline.pdf.render import render_page_png


CATEGORIES = {"missing_false_none", "missing_true_none", "resolved_partial_or_wrong_positive"}


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _variant(png: bytes, dpi: int) -> RiskImageVariant:
    image = Image.open(io.BytesIO(png)).convert("L")
    height = max(1, round(image.height * 0.34))
    width = max(1, min(image.width, round(image.width * 0.82)))
    crop = ImageOps.autocontrast(image.crop((0, 0, width, height)))
    return RiskImageVariant(
        family="grayscale_autocontrast",
        variant="risk_rapidocr_gray",
        pixel_buffer=crop.tobytes(),
        width=crop.width,
        height=crop.height,
        mode=crop.mode,
        crop_x0=0,
        crop_y0=0,
        crop_width=width,
        crop_height=height,
        dpi=dpi,
        deskew_angle_degrees=0.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--folds", required=True)
    parser.add_argument("--readings", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    folds = {int(value) for value in args.folds.split(",") if value.strip()}
    cases = [
        row for row in _jsonl(args.manifest)
        if row["fold"] in folds and row["category"] in CATEGORIES
    ]
    cases.sort(key=lambda row: str(row["case_id"]))
    readings = []
    case_values: dict[str, list[str]] = {str(row["case_id"]): [] for row in cases}
    elapsed: list[float] = []
    started = time.perf_counter()
    for case in cases:
        native, pages, _ = extract_document_spans(args.pdf_dir / str(case["pdf_name"]), prefer_liteparse=True)
        for page in pages:
            page_started = time.perf_counter()
            png = render_page_png(args.pdf_dir / str(case["pdf_name"]), page.page_index, dpi=args.dpi)
            variant = _variant(png, args.dpi)
            spans, reason = read_risk_variant(variant, page_index=page.page_index)
            page_spans = list(native) + list(spans)
            candidates = extract_risk_spatial_candidates(spans)
            values = [candidate.normalized_value for candidate in candidates if candidate.normalized_value]
            case_values[str(case["case_id"])].extend(values)
            context = "strong" if any(
                candidate.page_index == page.page_index for candidate in extract_risk_spatial_candidates(page_spans)
            ) else "none"
            reading = {
                "case_id": case["case_id"],
                "fold": case["fold"],
                "category": case["category"],
                "page_index": page.page_index,
                "dpi": args.dpi,
                "crop_name": "risk_top_0.34_x0_0.82",
                "crop_box_fraction": {"x0": 0.0, "y0": 0.0, "x1": 0.82, "y1": 0.34},
                "deskew_angle_degrees": 0.0,
                "engine": "rapidocr",
                "family": variant.family,
                "variant": variant.variant,
                "elapsed_ms": round((time.perf_counter() - page_started) * 1000.0, 3),
                "visible_case_ids": sorted(visible_case_ids_on_page(page_spans, page_index=page.page_index)),
                "context_quality": context,
                "anchor_quality": "exact" if candidates else "none",
                "raw_lines": [span.text for span in spans],
                "normalized_flags": values[0] if values else None,
                "explicit_none": "none" in values,
                "accepted": False,
                "rejection_reasons": [reason] if reason else ["diagnostic_only_no_fusion"],
            }
            readings.append(reading)
            elapsed.append(float(reading["elapsed_ms"]))

    case_index = {str(row["case_id"]): row for row in cases}
    case_rows = []
    for case_id in sorted(case_values):
        case = case_index[case_id]
        values = set(case_values[case_id])
        truth = str(case["truth_risk_value"])
        case_rows.append({
            "case_id": case_id,
            "fold": case["fold"],
            "category": case["category"],
            "truth_risk_value": truth,
            "rapidocr_values": sorted(values),
            "exact": truth in values,
            "false_clean": "none" in values and truth != "none",
        })

    def metrics(rows):
        positive = [row for row in rows if row["truth_risk_value"] != "none"]
        predicted = [row for row in rows if any(value != "none" for value in row["rapidocr_values"])]
        tp = sum(row["truth_risk_value"] in row["rapidocr_values"] and row["truth_risk_value"] != "none" for row in rows)
        return {
            "cases": len(rows),
            "exact": sum(row["exact"] for row in rows),
            "exact_rate": sum(row["exact"] for row in rows) / len(rows) if rows else 0.0,
            "positive_precision": tp / len(predicted) if predicted else 0.0,
            "positive_recall": tp / len(positive) if positive else 0.0,
            "false_clean_count": sum(row["false_clean"] for row in rows),
        }

    summary = {
        "mode": "rapidocr-diagnostic-all-pages",
        "metrics": {"overall": metrics(case_rows)},
        "by_fold": {str(fold): metrics([row for row in case_rows if row["fold"] == fold]) for fold in sorted({row["fold"] for row in case_rows})},
        "by_category": {category: metrics([row for row in case_rows if row["category"] == category]) for category in sorted(CATEGORIES)},
        "by_flag": {},
        "cases": case_rows,
        "runtime": {
            "ocr_calls": len(readings),
            "full_ocr_pages": len(readings),
            "mean_elapsed_ms": statistics.mean(elapsed) if elapsed else 0.0,
            "p50_elapsed_ms": sorted(elapsed)[len(elapsed) // 2] if elapsed else None,
            "total_wall_seconds": time.perf_counter() - started,
        },
        "note": "Diagnostic RapidOCR readings are not accepted production evidence; no fusion or visibility gate is applied.",
    }
    for flag in ALL_FLAGS:
        truth_cases = [row for row in case_rows if flag in str(row["truth_risk_value"]).split("|")]
        pred_cases = [row for row in case_rows if any(flag in value.split("|") for value in row["rapidocr_values"])]
        tp = sum(row in truth_cases and row in pred_cases for row in case_rows)
        summary["by_flag"][flag] = {
            "truth_cases": len(truth_cases),
            "predicted_cases": len(pred_cases),
            "precision": tp / len(pred_cases) if pred_cases else 0.0,
            "recall": tp / len(truth_cases) if truth_cases else 0.0,
        }

    args.readings.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.readings.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in readings), encoding="utf-8")
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
