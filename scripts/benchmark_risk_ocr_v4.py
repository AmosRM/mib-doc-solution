#!/usr/bin/env python3
"""Development-only benchmark of the complete conservative Risk OCR v4 path."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mib_pipeline.ocr.risk_v4 import run_risk_ocr_v4
from mib_pipeline.pdf.liteparse_adapter import extract_document_spans


CATEGORIES = {
    "missing_false_none",
    "missing_true_none",
    "resolved_partial_or_wrong_positive",
}


def _rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _metrics(rows):
    exact = sum(row["exact"] for row in rows)
    positives = [row for row in rows if row["truth_risk_value"] != "none"]
    predicted_positive = [row for row in rows if row["candidate_value"] not in {None, "none"}]
    true_positive = sum(
        row["candidate_value"] == row["truth_risk_value"] != "none"
        for row in rows
    )
    return {
        "cases": len(rows),
        "exact": exact,
        "exact_rate": exact / len(rows) if rows else 0.0,
        "positive_precision": true_positive / len(predicted_positive) if predicted_positive else 0.0,
        "positive_recall": true_positive / len(positives) if positives else 0.0,
        "false_clean_count": sum(
            row["candidate_value"] == "none" and row["truth_risk_value"] != "none"
            for row in rows
        ),
        "candidate_count": sum(row["candidate_value"] is not None for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--folds", required=True)
    parser.add_argument("--readings", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    folds = {int(value) for value in args.folds.split(",") if value.strip()}
    cases = [
        row for row in _rows(args.manifest)
        if row["fold"] in folds and row["category"] in CATEGORIES
    ]
    cases.sort(key=lambda row: str(row["case_id"]))
    output_readings = []
    case_rows = []
    started = time.perf_counter()
    for case in cases:
        pdf_path = args.pdf_dir / str(case["pdf_name"])
        native, pages, _ = extract_document_spans(pdf_path, prefer_liteparse=True)
        result = run_risk_ocr_v4(
            pdf_path,
            active_case_id=str(case["case_id"]),
            all_spans=list(native),
            page_count=len(pages),
            base_risk_resolved=False,
        )
        candidate_value = result.candidate.normalized_value if result.candidate else None
        output_readings.extend(
            {
                "case_id": case["case_id"],
                "fold": case["fold"],
                "category": case["category"],
                "page_index": reading.page_index,
                "engine": reading.engine,
                "family": reading.family,
                "variant": reading.variant,
                "normalized_value": reading.normalized_value,
                "explicit_none": reading.explicit_none,
                "case_ids_on_page": sorted(reading.case_ids_on_page),
                "context_quality": reading.context_quality,
                "anchor_quality": reading.anchor_quality,
                "mean_confidence": reading.mean_confidence,
                "original_pixel_visibility": reading.original_pixel_visibility,
                "rejection_reasons": list(reading.rejection_reasons),
            }
            for reading in result.readings
        )
        case_rows.append(
            {
                "case_id": case["case_id"],
                "fold": case["fold"],
                "category": case["category"],
                "truth_risk_value": case["truth_risk_value"],
                "candidate_value": candidate_value,
                "exact": candidate_value == case["truth_risk_value"],
                "reading_count": len(result.readings),
                "full_ocr_pages": result.full_ocr_pages,
                "elapsed_ms": result.elapsed_ms,
                "rejection_reasons": result.rejection_reasons,
            }
        )

    summary = {
        "mode": "risk-ocr-v4-conservative-fusion",
        "metrics": {"overall": _metrics(case_rows)},
        "by_fold": {
            str(fold): _metrics([row for row in case_rows if row["fold"] == fold])
            for fold in sorted(folds)
        },
        "by_category": {
            category: _metrics([row for row in case_rows if row["category"] == category])
            for category in sorted(CATEGORIES)
        },
        "cases": case_rows,
        "runtime": {
            "total_wall_seconds": time.perf_counter() - started,
            "mean_case_elapsed_ms": statistics.mean(row["elapsed_ms"] for row in case_rows) if case_rows else 0.0,
            "full_ocr_pages": sum(row["full_ocr_pages"] for row in case_rows),
            "reading_count": len(output_readings),
        },
        "note": "Production-style v4 fusion benchmark; no output is enabled by this diagnostic script.",
    }
    args.readings.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.readings.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in output_readings),
        encoding="utf-8",
    )
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
