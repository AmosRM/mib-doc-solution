#!/usr/bin/env python3
"""Benchmark bounded Tesseract risk readings without changing production code."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mib_pipeline.extraction.baseline import ALL_FLAGS
from mib_pipeline.extraction.risk import (
    biometric_context_pages,
    extract_agreed_risk_candidate,
    extract_risk_spatial_candidates,
    visible_case_ids_on_page,
)
from mib_pipeline.ocr.tesseract import risk_row_ocr_variants
from mib_pipeline.ocr.risk_preprocess import build_risk_variants
from mib_pipeline.ocr.tesseract import _ocr_image
from mib_pipeline.pdf.liteparse_adapter import extract_document_spans
from mib_pipeline.pdf.render import render_page_png


BENCHMARK_CATEGORIES = {
    "missing_false_none",
    "missing_true_none",
    "resolved_partial_or_wrong_positive",
}
VARIANT_ORDER = (
    "risk_gray_block",
    "risk_gray_sparse",
    "risk_threshold_block",
    "risk_threshold_sparse",
)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _flag_set(value: str | None) -> set[str]:
    if not value or value in {"none", "unresolved"}:
        return set()
    return set(value.split("|"))


def _quality(page_spans, page_index: int) -> tuple[str, str]:
    context_pages = biometric_context_pages(
        [span for span in page_spans if span.page_index == page_index]
    )
    context = "strong" if page_index in context_pages else "none"
    anchor = "none"
    if any(extract_risk_spatial_candidates(page_spans)):
        anchor = "exact"
    return context, anchor


def _safe_case_ids(spans, page_index: int) -> set[str]:
    try:
        return visible_case_ids_on_page(spans, page_index=page_index)
    except (AttributeError, TypeError):
        return set()


def _supported_value(variants, active_case_id: str, page_case_ids: set[str]) -> str | None:
    by_value: dict[str, set[str]] = defaultdict(set)
    for family, _variant, spans in variants:
        for candidate in extract_risk_spatial_candidates(spans):
            if candidate.normalized_value is not None:
                by_value[candidate.normalized_value].add(family)
    supported = {value: families for value, families in by_value.items() if len(families) >= 2}
    if len(supported) != 1:
        return None
    value = next(iter(supported))
    candidate = extract_agreed_risk_candidate(
        variants,
        active_case_id=active_case_id,
        page_case_ids=page_case_ids,
    )
    if candidate is not None and candidate.normalized_value == value:
        return value
    # The diagnostic rule deliberately ignores only isolated outliers; it does
    # not bypass the production page/case/context gates.
    if page_case_ids != {active_case_id}:
        return None
    return value


def _reading_row(
    *,
    case: dict[str, object],
    page_index: int,
    dpi: int,
    variant_name: str,
    family: str,
    spans,
    page_spans,
    accepted: bool,
    acceptance_value: str | None,
    rejection_reasons: list[str],
    elapsed_ms: float,
    deskew_angle_degrees: float = 0.0,
) -> dict[str, object]:
    values = [candidate.normalized_value for candidate in extract_risk_spatial_candidates(spans)]
    value = values[0] if values else None
    return {
        "case_id": case["case_id"],
        "fold": case["fold"],
        "category": case["category"],
        "page_index": page_index,
        "dpi": dpi,
        "crop_name": "risk_top_0.34_x0_0.82",
        "crop_box_fraction": {"x0": 0.0, "y0": 0.0, "x1": 0.82, "y1": 0.34},
        "deskew_angle_degrees": deskew_angle_degrees,
        "engine": "tesseract",
        "family": family,
        "variant": variant_name,
        "elapsed_ms": round(elapsed_ms, 3),
        "visible_case_ids": sorted(_safe_case_ids(page_spans, page_index)),
        "context_quality": _quality(page_spans, page_index)[0],
        "anchor_quality": _quality(spans, page_index)[1],
        "raw_lines": [span.text for span in spans],
        "normalized_flags": value,
        "explicit_none": value == "none",
        "accepted": accepted,
        "acceptance_value": acceptance_value,
        "rejection_reasons": rejection_reasons,
        "normalized_value_in_closed_vocabulary": (
            value is None or value == "none" or _flag_set(value) <= set(ALL_FLAGS)
        ),
    }


def benchmark(manifest: list[dict[str, object]], pdf_dir: Path, folds: set[int], dpi: int, mode: str):
    selected = [
        case
        for case in manifest
        if case["fold"] in folds and case["category"] in BENCHMARK_CATEGORIES
    ]
    selected.sort(key=lambda row: str(row["case_id"]))
    readings: list[dict[str, object]] = []
    case_pages: dict[str, dict[str, object]] = defaultdict(lambda: {"pages": [], "elapsed_ms": []})
    wall_started = time.perf_counter()
    for case in selected:
        pdf_path = pdf_dir / str(case["pdf_name"])
        native_spans, pages, _backend = extract_document_spans(pdf_path, prefer_liteparse=True)
        for page in pages:
            page_started = time.perf_counter()
            png = render_page_png(pdf_path, page.page_index, dpi=dpi)
            variant_angles: dict[str, float] = {}
            if mode == "tesseract-all-pages":
                variants = risk_row_ocr_variants(png, page_index=page.page_index)
            else:
                prepared = build_risk_variants(png, dpi=dpi)
                variants = []
                for image_variant in prepared:
                    variant_angles[image_variant.variant] = image_variant.deskew_angle_degrees
                    variants.append(
                        (
                            image_variant.family,
                            image_variant.variant,
                            _ocr_image(
                                image_variant.to_image(),
                                page_index=page.page_index,
                                config="--psm 6",
                                variant=image_variant.variant,
                            ),
                        )
                    )
            page_spans = list(native_spans)
            for _, _, spans in variants:
                page_spans.extend(spans)
            case_pages[str(case["case_id"])]["pages"].append(page.page_index)
            case_pages[str(case["case_id"])]["elapsed_ms"].append(
                (time.perf_counter() - page_started) * 1000.0
            )
            page_case_ids = _safe_case_ids(page_spans, page.page_index)
            production = extract_agreed_risk_candidate(
                variants,
                active_case_id=str(case["case_id"]),
                page_case_ids=page_case_ids,
            )
            supported = _supported_value(
                variants,
                str(case["case_id"]),
                page_case_ids,
            )
            for family, variant_name, spans in variants:
                value = next(
                    (candidate.normalized_value for candidate in extract_risk_spatial_candidates(spans)),
                    None,
                )
                reasons = [] if value is not None else ["no_closed_vocabulary_value"]
                readings.append(
                    _reading_row(
                        case=case,
                        page_index=page.page_index,
                        dpi=dpi,
                        variant_name=variant_name,
                        family=family,
                        spans=spans,
                        page_spans=page_spans,
                        accepted=production is not None,
                        acceptance_value=production.normalized_value if production else None,
                        rejection_reasons=reasons,
                        elapsed_ms=(time.perf_counter() - page_started) * 1000.0,
                        deskew_angle_degrees=variant_angles.get(variant_name, 0.0),
                    )
                )
            case_pages[str(case["case_id"])].setdefault("production", []).append(
                production.normalized_value if production else None
            )
            case_pages[str(case["case_id"])].setdefault("supported", []).append(supported)
            case_pages[str(case["case_id"])].setdefault("any_values", []).extend(
                candidate.normalized_value
                for _, _, spans in variants
                for candidate in extract_risk_spatial_candidates(spans)
                if candidate.normalized_value is not None
            )
    total_wall = time.perf_counter() - wall_started
    summary = summarize(manifest, selected, readings, case_pages, total_wall, mode)
    return readings, summary


def summarize(manifest, selected, readings, case_pages, total_wall, mode):
    by_id = {str(case["case_id"]): case for case in selected}
    case_summary = []
    for case_id in sorted(case_pages):
        case = by_id[case_id]
        truth = str(case["truth_risk_value"])
        production_values = {v for v in case_pages[case_id].get("production", []) if v}
        supported_values = {v for v in case_pages[case_id].get("supported", []) if v}
        any_values = set(case_pages[case_id].get("any_values", []))
        case_summary.append(
            {
                "case_id": case_id,
                "fold": case["fold"],
                "category": case["category"],
                "truth_risk_value": truth,
                "production_values": sorted(production_values),
                "supported_values": sorted(supported_values),
                "oracle_values": sorted(any_values),
                "production_exact": truth in production_values,
                "supported_exact": truth in supported_values,
                "oracle_exact": truth in any_values,
                "production_false_clean": "none" in production_values and truth != "none",
                "supported_false_clean": "none" in supported_values and truth != "none",
                "oracle_false_clean": "none" in any_values and truth != "none",
            }
        )

    def metrics(rows):
        total = len(rows)
        exact = sum(bool(row["production_exact"]) for row in rows)
        supported_exact = sum(bool(row["supported_exact"]) for row in rows)
        oracle_exact = sum(bool(row["oracle_exact"]) for row in rows)
        positive = [row for row in rows if row["truth_risk_value"] != "none"]
        predicted_positive = [row for row in rows if row["production_values"] and row["production_values"] != ["none"]]
        positive_tp = sum(row["truth_risk_value"] in row["production_values"] and row["truth_risk_value"] != "none" for row in rows)
        return {
            "cases": total,
            "production_exact": exact,
            "production_exact_rate": exact / total if total else 0.0,
            "supported_exact": supported_exact,
            "supported_exact_rate": supported_exact / total if total else 0.0,
            "oracle_exact": oracle_exact,
            "oracle_exact_rate": oracle_exact / total if total else 0.0,
            "positive_truth_cases": len(positive),
            "positive_exact_recall": positive_tp / len(positive) if positive else 0.0,
            "positive_predicted_cases": len(predicted_positive),
            "positive_exact_precision": positive_tp / len(predicted_positive) if predicted_positive else 0.0,
            "false_clean_count": sum(row["production_false_clean"] for row in rows),
            "supported_false_clean_count": sum(row["supported_false_clean"] for row in rows),
            "oracle_false_clean_count": sum(row["oracle_false_clean"] for row in rows),
        }

    grouped = {"overall": metrics(case_summary)}
    for key, values in (
        ("fold", sorted({row["fold"] for row in case_summary})),
        ("category", sorted({row["category"] for row in case_summary})),
    ):
        grouped[key] = {
            str(value): metrics([row for row in case_summary if row[key] == value])
            for value in values
        }

    flag_metrics = {}
    for flag in ALL_FLAGS:
        truth_cases = [row for row in case_summary if flag in _flag_set(str(row["truth_risk_value"]))]
        predicted_cases = [row for row in case_summary if any(flag in _flag_set(value) for value in row["production_values"])]
        true_positive = sum(flag in _flag_set(str(row["truth_risk_value"])) and any(flag in _flag_set(value) for value in row["production_values"]) for row in case_summary)
        flag_metrics[flag] = {
            "truth_cases": len(truth_cases),
            "predicted_cases": len(predicted_cases),
            "precision": true_positive / len(predicted_cases) if predicted_cases else 0.0,
            "recall": true_positive / len(truth_cases) if truth_cases else 0.0,
        }

    elapsed = [float(row["elapsed_ms"]) for row in readings]
    summary = {
        "mode": mode,
        "selected_cases": len(selected),
        "folds": sorted({int(fold) for fold in {case["fold"] for case in selected}}),
        "categories": sorted(BENCHMARK_CATEGORIES),
        "metrics": grouped,
        "by_flag": flag_metrics,
        "explicit_none": {
            "truth_none_cases": sum(row["truth_risk_value"] == "none" for row in case_summary),
            "accepted_none_cases": sum("none" in row["production_values"] for row in case_summary),
            "exact_none_cases": sum(row["truth_risk_value"] == "none" and "none" in row["production_values"] for row in case_summary),
            "false_clean_count": sum(row["production_false_clean"] for row in case_summary),
        },
        "cases": case_summary,
        "runtime": {
            "ocr_calls": len(readings),
            "screened_pages": 0,
            "full_ocr_pages": len({(row["case_id"], row["page_index"]) for row in readings}),
            "mean_elapsed_ms": statistics.mean(elapsed) if elapsed else 0.0,
            "p50_elapsed_ms": _percentile(elapsed, 0.50),
            "p95_elapsed_ms": _percentile(elapsed, 0.95),
            "total_wall_seconds": total_wall,
        },
        "reading_counts": {
            f"{engine}:{variant}": count
            for (engine, variant), count in sorted(
                Counter((row["engine"], row["variant"]) for row in readings).items()
            )
        },
        "oracle_note": "oracle_exact is truth-aware diagnostic upper bound only; never production behavior",
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["tesseract-all-pages", "tesseract-preprocess"],
        required=True,
    )
    parser.add_argument("--folds", required=True)
    parser.add_argument("--readings", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    manifest = _read_jsonl(args.manifest)
    folds = {int(value) for value in args.folds.split(",") if value.strip()}
    readings, summary = benchmark(manifest, args.pdf_dir, folds, args.dpi, args.mode)
    args.readings.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.readings.open("w", encoding="utf-8") as handle:
        for row in readings:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
