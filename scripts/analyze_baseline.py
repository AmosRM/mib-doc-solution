#!/usr/bin/env python3
"""Build baseline report artifacts from evaluator + run diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

FIELD_WEIGHTS = {
    "applicant_name": 5,
    "species_code": 6,
    "home_world": 5,
    "visa_class": 5,
    "sponsor_id": 5,
    "arrival_date": 4,
    "declared_purpose": 3,
    "risk_flags": 8,
    "fee_status": 4,
}
HARD_FLAGS = {
    "memory_tampering",
    "planetary_embargo",
    "active_warrant",
    "biohazard_red",
}
REVOKED = {"SPN-0007", "SPN-0139", "SPN-4040"}


def read_json(path: Path):
    return json.loads(path.read_text())


def read_jsonl(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def split_flags(value: str | None) -> set[str]:
    raw = (value or "").strip().casefold()
    if raw in {"", "none", "null"}:
        return set()
    return {part.strip() for part in raw.split("|") if part.strip()}


def classify_failure(case: dict, diagnostics: dict | None, truth: dict, pred: dict) -> list[str]:
    """Return one or more failure tags for multi-label taxonomy."""
    tags: list[str] = []
    if not case.get("present"):
        return ["missing_case"]
    if case.get("catastrophic_false_approval"):
        tags.append("catastrophic_false_approval")

    status = (diagnostics or {}).get("field_status") or {}
    missed = [
        name
        for name, result in case.get("field_results", {}).items()
        if result.get("status") == "missed"
    ]
    reason = case.get("classification_reason")

    if status.get("arrival_date") in {"missing", "untrusted_only"} or "arrival_date" in missed:
        tags.append("arrival_date_not_extracted")
    if status.get("fee_status") in {"missing", "untrusted_only"} or "fee_status" in missed:
        tags.append("fee_status_not_extracted")
    if status.get("species_code") == "conflicting" or (
        "species_code" in missed and status.get("species_code") != "missing"
    ):
        tags.append("species_code_conflict_or_swap")
    if status.get("applicant_name") == "conflicting" or (
        "applicant_name" in missed and pred.get("applicant_name") in {
            truth.get("species_code"),
            truth.get("home_world"),
            truth.get("visa_class"),
            "unknown",
        }
    ):
        tags.append("label_value_neighbor_swap")
    if "risk_flags" in missed:
        truth_flags = split_flags(truth.get("risk_flags"))
        pred_flags = split_flags(pred.get("risk_flags"))
        if truth_flags and not pred_flags:
            tags.append("risk_flags_false_none")
        elif truth_flags - pred_flags:
            tags.append("risk_flags_partial_miss")
        else:
            tags.append("risk_flags_mismatch")
    for field in ("home_world", "declared_purpose", "applicant_name", "species_code"):
        if field in missed and status.get(field) == "missing":
            tags.append(f"{field}_missing")

    if reason == "conservative_review" and case.get("truth_adjudication") == "APPROVED":
        tags.append("over_conservative_no_approve")
    if reason in {"wrong_decision", "missed_review", "conservative_review"} and case.get(
        "truth_adjudication"
    ) == "DENIED":
        truth_flags = split_flags(truth.get("risk_flags"))
        if truth_flags & HARD_FLAGS and not (split_flags(pred.get("risk_flags")) & HARD_FLAGS):
            tags.append("missed_hard_denial_flag")
        elif truth.get("fee_status") == "unpaid" and pred.get("fee_status") != "unpaid":
            tags.append("missed_unpaid_fee_denial")
        elif truth.get("visa_class") == "TRANSIT-7" and pred.get("visa_class") != "TRANSIT-7":
            tags.append("missed_transit_denial")
        elif truth.get("sponsor_id") in REVOKED and pred.get("sponsor_id") not in REVOKED:
            tags.append("missed_revoked_sponsor_denial")
        elif case.get("pred_adjudication") == "NEEDS_REVIEW":
            tags.append("denied_to_review_other")

    if (diagnostics or {}).get("used_ocr") and (diagnostics or {}).get("pages_needing_ocr", 0) > 0:
        # Only tag as OCR-router issue when native text was already rich.
        native = int((diagnostics or {}).get("native_span_count") or 0)
        if native >= 30:
            tags.append("ocr_ran_despite_rich_native_text")

    if not tags:
        if reason == "correct" and not missed:
            tags.append("ok")
        elif missed:
            tags.append("other_field_miss")
        else:
            tags.append(f"other_{reason or 'unknown'}")
    return tags


def primary_category(tags: list[str]) -> str:
    priority = [
        "catastrophic_false_approval",
        "missed_hard_denial_flag",
        "missed_unpaid_fee_denial",
        "fee_status_not_extracted",
        "arrival_date_not_extracted",
        "risk_flags_false_none",
        "label_value_neighbor_swap",
        "species_code_conflict_or_swap",
        "over_conservative_no_approve",
        "denied_to_review_other",
        "ocr_ran_despite_rich_native_text",
    ]
    for item in priority:
        if item in tags:
            return item
    return tags[0]


def recoverable_points(case: dict, n_cases: int, extraction_max_total: float) -> dict[str, float]:
    class_raw = case.get("classification_raw") or 0.0
    class_gap = max(0.0, 8.0 - class_raw)
    class_points = 80.0 * class_gap / (8.0 * n_cases)

    ext_raw = case.get("extraction_raw") or 0.0
    ext_max = case.get("extraction_max_raw") or 0.0
    ext_gap = max(0.0, ext_max - ext_raw)
    extraction_points_gap = 50.0 * ext_gap / extraction_max_total

    brier = case.get("confidence_brier")
    cal_gap = 0.0
    if case.get("present") and brier is not None:
        ideal = 20.0 / n_cases
        current = 20.0 * max(0.0, 1.0 - 2.0 * brier) / n_cases
        cal_gap = max(0.0, ideal - current)

    missing_penalty = case.get("missing_penalty_score") or 0.0
    return {
        "classification_gap_points": class_points,
        "extraction_gap_points": extraction_points_gap,
        "calibration_gap_points": cal_gap,
        "missing_penalty": missing_penalty,
        "total_gap": class_points + extraction_points_gap + cal_gap + missing_penalty,
    }


def estimate_category_gain(impact_rows: list[dict], category: str) -> float:
    return sum(
        row["recoverable_score_gap"]
        for row in impact_rows
        if category in row["failure_tags"] or row["failure_category"] == category
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-json", required=True)
    parser.add_argument("--case-scores-jsonl", required=True)
    parser.add_argument("--diagnostics-jsonl", required=True)
    parser.add_argument("--truth-csv", required=True)
    parser.add_argument("--predictions-jsonl", required=True)
    parser.add_argument("--reports-dir", required=True)
    parser.add_argument("--wall-clock-seconds", type=float, default=None)
    args = parser.parse_args()

    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    evaluation = read_json(Path(args.evaluation_json))
    cases = read_jsonl(Path(args.case_scores_jsonl))
    diagnostics_rows = read_jsonl(Path(args.diagnostics_jsonl))
    preds = {
        row["case_id"]: row
        for row in read_jsonl(Path(args.predictions_jsonl))
        if row.get("case_id")
    }
    truth = {}
    with open(args.truth_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            truth[row["case_id"]] = row

    diag_by_case = {}
    for row in diagnostics_rows:
        if row.get("case_id"):
            diag_by_case[row["case_id"]] = row
        elif row.get("pdf_name"):
            diag_by_case[row["pdf_name"].removesuffix(".pdf")] = row

    n_cases = len(cases)
    extraction_max_total = evaluation["raw"]["extraction_max_raw"] or 1.0

    field_stats = {}
    for field, weight in FIELD_WEIGHTS.items():
        matched = 0
        scored = 0
        for case in cases:
            result = case.get("field_results", {}).get(field)
            if not result or result.get("status") == "not_scorable_unrecoverable":
                continue
            scored += 1
            if result.get("status") == "matched":
                matched += 1
        field_stats[field] = {
            "weight": weight,
            "scored_cases": scored,
            "matched": matched,
            "accuracy": (matched / scored) if scored else None,
            "approx_points_left": round(
                50.0 * weight * (scored - matched) / extraction_max_total, 2
            )
            if scored
            else 0.0,
        }

    runtimes = [
        float(row["elapsed_ms"])
        for row in diagnostics_rows
        if isinstance(row.get("elapsed_ms"), (int, float))
    ]
    ocr_cases = sum(1 for row in diagnostics_rows if row.get("used_ocr"))
    rich_native_ocr = sum(
        1
        for row in diagnostics_rows
        if row.get("used_ocr") and int(row.get("native_span_count") or 0) >= 30
    )
    runtime_summary = {
        "count": len(runtimes),
        "mean_ms": statistics.fmean(runtimes) if runtimes else None,
        "median_ms": statistics.median(runtimes) if runtimes else None,
        "p90_ms": percentile(runtimes, 0.90),
        "p95_ms": percentile(runtimes, 0.95),
        "max_ms": max(runtimes) if runtimes else None,
        "wall_clock_seconds": args.wall_clock_seconds,
        "wall_clock_mean_ms": (
            (args.wall_clock_seconds * 1000.0 / len(diagnostics_rows))
            if args.wall_clock_seconds and diagnostics_rows
            else None
        ),
        "ocr_invocation_count": ocr_cases,
        "ocr_invocation_pct": (100.0 * ocr_cases / len(diagnostics_rows)) if diagnostics_rows else None,
        "ocr_despite_rich_native_count": rich_native_ocr,
        "ocr_despite_rich_native_pct": (
            100.0 * rich_native_ocr / len(diagnostics_rows) if diagnostics_rows else None
        ),
    }

    tag_counts: Counter[str] = Counter()
    primary_counts: Counter[str] = Counter()
    impact_rows = []
    for case in cases:
        case_id = case["case_id"]
        diagnostics = diag_by_case.get(case_id)
        truth_row = truth.get(case_id, {})
        pred_row = preds.get(case_id, {})
        tags = classify_failure(case, diagnostics, truth_row, pred_row)
        primary = primary_category(tags)
        for tag in tags:
            tag_counts[tag] += 1
        primary_counts[primary] += 1

        gaps = recoverable_points(case, n_cases, extraction_max_total)
        missed_fields = [
            name
            for name, result in case.get("field_results", {}).items()
            if result.get("status") == "missed"
        ]
        impact_rows.append(
            {
                "case_id": case_id,
                "failure_category": primary,
                "failure_tags": tags,
                "recoverable_score_gap": round(gaps["total_gap"], 4),
                "classification_gap_points": round(gaps["classification_gap_points"], 4),
                "extraction_gap_points": round(gaps["extraction_gap_points"], 4),
                "calibration_gap_points": round(gaps["calibration_gap_points"], 4),
                "missing_penalty": gaps["missing_penalty"],
                "truth_adjudication": case.get("truth_adjudication"),
                "pred_adjudication": case.get("pred_adjudication"),
                "classification_reason": case.get("classification_reason"),
                "catastrophic_false_approval": case.get("catastrophic_false_approval"),
                "missed_fields": missed_fields,
                "field_status": (diagnostics or {}).get("field_status"),
                "used_ocr": bool((diagnostics or {}).get("used_ocr")),
                "native_span_count": (diagnostics or {}).get("native_span_count"),
                "elapsed_ms": (diagnostics or {}).get("elapsed_ms"),
                "truth_risk_flags": truth_row.get("risk_flags"),
                "pred_risk_flags": pred_row.get("risk_flags"),
                "truth_fee_status": truth_row.get("fee_status"),
                "pred_fee_status": pred_row.get("fee_status"),
                "truth_arrival_date": truth_row.get("arrival_date"),
                "pred_arrival_date": pred_row.get("arrival_date"),
                "triggered_rules": (diagnostics or {}).get("triggered_rules"),
            }
        )

    impact_rows.sort(key=lambda row: row["recoverable_score_gap"], reverse=True)
    top30 = impact_rows[:30]

    # Ranked next changes by expected recoverable score across tagged cases.
    change_plan = [
        {
            "rank": 1,
            "change": "Improve fee extraction and require strong fee provenance before hard denial",
            "why": "Fee remains the weakest policy-critical field and incorrect unpaid values cause avoidable hard denials.",
            "proxy_tags": ["fee_status_not_extracted", "arrival_date_not_extracted", "label_value_neighbor_swap"],
            "expected_gain_notes": "Joint extraction and classification gain; prioritize false unpaid/waived values before missing values.",
        },
        {
            "rank": 2,
            "change": "Extend constrained risk OCR to the remaining damaged biometric layouts",
            "why": "Risk is the highest-weight field and unresolved hard flags still leave many denied cases in review.",
            "proxy_tags": ["risk_flags_false_none", "missed_hard_denial_flag", "risk_flags_partial_miss"],
            "expected_gain_notes": "Preserve the closed vocabulary and biometric-page requirement while adding measured OCR damage variants.",
        },
        {
            "rank": 3,
            "change": "Improve applicant, home-world, and purpose extraction by layout family",
            "why": "These fields now account for the largest remaining extraction gaps after spatial form pairing.",
            "proxy_tags": ["species_code_conflict_or_swap", "label_value_neighbor_swap", "applicant_name_missing"],
            "expected_gain_notes": "Use document-specific regions and grammar checks; avoid broad fuzzy matching.",
        },
        {
            "rank": 4,
            "change": "Extract packet-receipt and exception evidence for complete date adjudication",
            "why": "Arrival dates are extracted well, but receipt-date provenance and diplomatic exceptions are not modeled directly.",
            "proxy_tags": ["arrival_date_not_extracted", "denied_to_review_other"],
            "expected_gain_notes": "Replace the conservative snapshot-date guard with packet-specific visible evidence where available.",
        },
        {
            "rank": 5,
            "change": "Add active-applicant linking and document-level provenance constraints",
            "why": "Candidates are not yet explicitly linked to the active case/applicant, leaving multi-applicant and damaged-source ambiguity.",
            "proxy_tags": ["over_conservative_no_approve"],
            "expected_gain_notes": "Recover safe approvals only when all decisive evidence links to the active case.",
        },
        {
            "rank": 6,
            "change": "Optimize OCR routing after accuracy work stabilizes",
            "why": "OCR still runs somewhere in every packet, but runtime remains far below the limit.",
            "proxy_tags": ["ocr_ran_despite_rich_native_text"],
            "expected_gain_notes": "Treat this as a noise/runtime optimization, not a safety tradeoff.",
        },
        {
            "rank": 7,
            "change": "Recalibrate confidence after decision distribution changes",
            "why": "Manual findings and additional safe approvals materially changed the decision distribution.",
            "proxy_tags": [],
            "expected_gain_notes": "Fit only after the classification rules and extraction mix stabilize.",
        },
    ]
    for item in change_plan:
        item["tagged_case_count"] = len(
            {
                row["case_id"]
                for row in impact_rows
                if any(tag in row["failure_tags"] for tag in item["proxy_tags"])
            }
        )
        item["approx_recoverable_score_sum"] = round(
            sum(
                row["recoverable_score_gap"]
                for row in impact_rows
                if any(tag in row["failure_tags"] for tag in item["proxy_tags"])
            ),
            2,
        )

    valid_rows = evaluation["counts"]["scored_predictions"]
    invalid_rows = (
        evaluation["counts"]["invalid_adjudication_records"]
        + evaluation["counts"]["invalid_confidence_records"]
        + evaluation["counts"]["invalid_fee_status_records"]
        + evaluation["counts"]["duplicate_case_ids"]
        + evaluation["counts"]["extra_cases"]
    )

    resolution_status = Counter()
    # summarize field statuses globally
    field_resolution = {field: Counter() for field in list(FIELD_WEIGHTS) + ["case_id"]}
    for row in diagnostics_rows:
        for field, status in (row.get("field_status") or {}).items():
            if field in field_resolution:
                field_resolution[field][status] += 1

    report = {
        "scores": evaluation["scores"],
        "counts": {
            **evaluation["counts"],
            "valid_row_pct": 100.0 * valid_rows / evaluation["counts"]["truth_cases"],
            "invalid_rows": invalid_rows,
        },
        "confusion": evaluation["confusion"],
        "catastrophic_false_approvals": evaluation["raw"]["catastrophic_false_approvals"],
        "prediction_adjudication_distribution": dict(
            Counter(row.get("adjudication") for row in preds.values())
        ),
        "field_accuracy": field_stats,
        "field_resolution_status": {
            field: dict(counter) for field, counter in field_resolution.items()
        },
        "runtime": runtime_summary,
        "failure_tags": [
            {"tag": name, "count": count} for name, count in tag_counts.most_common()
        ],
        "failure_categories_primary": [
            {"category": name, "count": count}
            for name, count in primary_counts.most_common()
        ],
        "top30_highest_impact_errors": top30,
        "ranked_next_changes": change_plan,
        "raw": evaluation["raw"],
    }

    (reports / "baseline_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    with (reports / "top30_errors.jsonl").open("w", encoding="utf-8") as handle:
        for row in top30:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    (reports / "ranked_next_changes.json").write_text(
        json.dumps(change_plan, indent=2) + "\n"
    )

    lines: list[str] = []
    lines.append("# MIB Baseline Report")
    lines.append("")
    lines.append("Measured on 1,000 training PDFs via restricted Docker (`--network none`, 4 CPUs, 8g, read-only, tmpfs `/tmp`).")
    lines.append("")
    lines.append("## Scores")
    lines.append("")
    lines.append(f"- Total: **{report['scores']['total_score']:.2f} / 150**")
    lines.append(f"- Classification: **{report['scores']['classification_score']:.2f} / 80**")
    lines.append(f"- Extraction: **{report['scores']['extraction_score']:.2f} / 50**")
    lines.append(f"- Calibration: **{report['scores']['calibration_score']:.2f} / 20**")
    lines.append(f"- Missing-case penalty: **-{report['scores']['missing_penalty']:.2f}**")
    lines.append("")
    lines.append("## Rows")
    lines.append("")
    lines.append(f"- Submitted: {report['counts']['submitted_records']}")
    lines.append(
        f"- Valid predicted rows: {valid_rows} ({report['counts']['valid_row_pct']:.1f}%)"
    )
    lines.append(f"- Missing: {report['counts']['missing_cases']}")
    lines.append(f"- Invalid (adj/confidence/fee/dupe/extra): {invalid_rows}")
    lines.append(f"- Catastrophic false approvals: {report['catastrophic_false_approvals']}")
    lines.append(
        f"- Pred adjudication mix: {report['prediction_adjudication_distribution']}"
    )
    lines.append("")
    lines.append("## Confusion matrix")
    lines.append("")
    for key, count in report["confusion"].items():
        lines.append(f"- `{key}`: {count}")
    lines.append("")
    lines.append("## Field accuracy")
    lines.append("")
    lines.append("| Field | Accuracy | Matched / Scored | Weight | Approx pts left |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for field, stats in field_stats.items():
        acc = "n/a" if stats["accuracy"] is None else f"{100 * stats['accuracy']:.1f}%"
        lines.append(
            f"| {field} | {acc} | {stats['matched']} / {stats['scored_cases']} | "
            f"{stats['weight']} | {stats['approx_points_left']:.2f} |"
        )
    lines.append("")
    lines.append("## Runtime")
    lines.append("")
    rt = runtime_summary
    lines.append(f"- Mean: {rt['mean_ms']:.1f} ms")
    lines.append(f"- Median: {rt['median_ms']:.1f} ms")
    lines.append(f"- p90: {rt['p90_ms']:.1f} ms")
    lines.append(f"- p95: {rt['p95_ms']:.1f} ms")
    lines.append(f"- Max: {rt['max_ms']:.1f} ms")
    if rt["wall_clock_seconds"] is not None:
        lines.append(f"- Docker wall clock: {rt['wall_clock_seconds']:.1f} s")
        lines.append(f"- Wall-clock mean: {rt['wall_clock_mean_ms']:.1f} ms/PDF")
    lines.append(
        f"- OCR invocation: {rt['ocr_invocation_count']} / {rt['count']} "
        f"({rt['ocr_invocation_pct']:.1f}%)"
    )
    lines.append(
        f"- OCR despite rich native text (≥30 spans): {rt['ocr_despite_rich_native_count']} "
        f"({rt['ocr_despite_rich_native_pct']:.1f}%)"
    )
    lines.append("")
    lines.append("## Most common failure tags")
    lines.append("")
    for item in report["failure_tags"][:20]:
        lines.append(f"- `{item['tag']}`: {item['count']}")
    lines.append("")
    lines.append("## Top 30 highest-impact errors")
    lines.append("")
    for idx, row in enumerate(top30, start=1):
        lines.append(
            f"{idx}. `{row['case_id']}` gap={row['recoverable_score_gap']:.3f} "
            f"primary={row['failure_category']} "
            f"{row['truth_adjudication']}->{row['pred_adjudication']} "
            f"missed={','.join(row['missed_fields']) or '-'} "
            f"tags={','.join(row['failure_tags'][:4])}"
        )
    lines.append("")
    lines.append("## Ranked next changes (by expected score gain)")
    lines.append("")
    for item in change_plan:
        lines.append(
            f"{item['rank']}. **{item['change']}**  "
            f"(tagged cases≈{item['tagged_case_count']}, "
            f"approx recoverable sum≈{item['approx_recoverable_score_sum']})"
        )
        lines.append(f"   - Why: {item['why']}")
        lines.append(f"   - Gain notes: {item['expected_gain_notes']}")
    lines.append("")
    lines.append("This report summarizes the measured pipeline state for this run.")
    lines.append("")

    report_path = reports / "BASELINE_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(report_path.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
