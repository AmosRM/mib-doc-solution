#!/usr/bin/env python3
"""Re-audit the manual-adjudicator-note residual without changing decisions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    predictions = _jsonl(args.predictions)
    diagnostics = _jsonl(args.diagnostics)
    candidate = _jsonl(args.candidate)
    truth = {
        row["case_id"]: row
        for row in csv.DictReader(args.truth.open(newline="", encoding="utf-8"))
    }
    pred_by_case = {str(row["case_id"]): row for row in predictions}
    candidate_by_case = {str(row["case_id"]): row for row in candidate}
    manual = [
        row
        for row in diagnostics
        if any(str(rule).startswith("MANUAL_FINDING:") for rule in row.get("triggered_rules", []))
    ]
    residual = [
        row
        for row in diagnostics
        if row.get("manual_note_ocr_span_count", 0) > 0
        and row.get("adjudication_evidence_status") != "resolved"
    ]
    manual_case_ids = {str(row["case_id"]) for row in manual}
    preserved_manual = [
        case_id
        for case_id in sorted(manual_case_ids)
        if pred_by_case[case_id].get("adjudication") != candidate_by_case[case_id].get("adjudication")
        or pred_by_case[case_id].get("confidence") != candidate_by_case[case_id].get("confidence")
    ]
    report = {
        "report_version": "pr51_imputation_v1_p4_note_audit",
        "baseline_manual_finding_cases": len(manual),
        "baseline_manual_finding_correct": sum(
            truth[str(row["case_id"])].get("adjudication") == row.get("adjudication")
            for row in manual
        ),
        "manual_finding_source_counts": {
            source: sum(row.get("adjudication_evidence_source") == source for row in manual)
            for source in sorted({row.get("adjudication_evidence_source") for row in manual})
        },
        "manual_path_decision_or_confidence_changes_under_imputation": preserved_manual,
        "residual_note_ocr_cases_without_resolved_finding": len(residual),
        "residual_note_ocr_span_count": sum(row.get("manual_note_ocr_span_count", 0) for row in residual),
        "residual_case_ids": sorted(str(row["case_id"]) for row in residual),
        "residual_decision_counts": {
            decision: sum(row.get("adjudication") == decision for row in residual)
            for decision in ("APPROVED", "DENIED", "NEEDS_REVIEW")
        },
        "unserialized_residual_dimensions": {
            "truncated_finding_prefixes": "not represented in frozen diagnostics; requires bounded supporting-text audit",
            "reason_template_matches": "not represented in frozen diagnostics; requires bounded supporting-text audit",
            "conflicting_note_labels": "not represented in frozen diagnostics; requires bounded supporting-text audit",
            "active_case_linkage_ambiguity": "not represented in frozen diagnostics; requires bounded supporting-text audit",
        },
        "gate": {
            "existing_294_path_preserved": len(manual) == 294 and not preserved_manual,
            "new_note_reader_accepted": False,
            "reason": "No new note-reader candidate was measured; residual supporting text and linkage evidence are not serialized in the frozen receipt, so a broad reader would not satisfy the visibility and active-case gates.",
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "P4_NOTE_AUDIT.json"
    md_path = args.output_dir / "P4_NOTE_AUDIT_RECEIPT.md"
    _write(json_path, report)
    md_path.write_text(
        "\n".join(
            [
                "# P4 residual adjudicator-note audit",
                "",
                f"- Existing exact `MANUAL_FINDING` path: **{report['baseline_manual_finding_cases']}/{report['baseline_manual_finding_correct']}**",
                f"- Manual-path decision/confidence changes under imputation: **{len(preserved_manual)}**",
                f"- Residual OCR-note cases without a resolved finding: **{report['residual_note_ocr_cases_without_resolved_finding']}**",
                f"- Residual OCR spans: **{report['residual_note_ocr_span_count']}**",
                "- New note reader accepted: **False**",
                "",
                "The frozen diagnostics do not retain note supporting text or exact linkage boxes for the remaining cohort. A broader fuzzy reader is therefore not promoted without a bounded crop audit and truncation/forgery red-team evidence.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"json": str(json_path), "receipt": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
