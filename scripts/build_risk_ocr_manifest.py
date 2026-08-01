#!/usr/bin/env python3
"""Build the deterministic, label-aware Risk OCR v4 benchmark manifest.

This is development tooling only.  The truth values stay in this artifact and
are never imported by the production pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mib_pipeline.extraction.baseline import normalize_risk_flags


MISSING_FALSE_NONE = "missing_false_none"
MISSING_TRUE_NONE = "missing_true_none"
RESOLVED_CORRECT_POSITIVE = "resolved_correct_positive"
RESOLVED_PARTIAL_OR_WRONG_POSITIVE = "resolved_partial_or_wrong_positive"
RESOLVED_CORRECT_NONE = "resolved_correct_none"
RESOLVED_WRONG_NONE = "resolved_wrong_none"
OTHER_RESOLVED_ERROR = "other_resolved_error"


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(value)
    return rows


def _normalized_risk(raw: object) -> str:
    value = normalize_risk_flags(str(raw or ""))
    return value or "unresolved"


def _category(baseline_status: str, baseline: str, truth: str) -> str:
    truth_is_none = truth == "none"
    baseline_is_none = baseline == "none"
    if baseline_status != "resolved":
        return MISSING_TRUE_NONE if truth_is_none else MISSING_FALSE_NONE
    if truth_is_none and baseline_is_none:
        return RESOLVED_CORRECT_NONE
    if truth_is_none and not baseline_is_none:
        return OTHER_RESOLVED_ERROR
    if not truth_is_none and baseline_is_none:
        return RESOLVED_WRONG_NONE
    if baseline == truth:
        return RESOLVED_CORRECT_POSITIVE
    return RESOLVED_PARTIAL_OR_WRONG_POSITIVE


def _fold(case_id: str) -> int:
    suffix = case_id.rsplit("-", 1)[-1]
    if not suffix.isdigit():
        raise ValueError(f"case ID has no integer suffix: {case_id}")
    return int(suffix) % 5


def build_manifest(
    truth_path: Path,
    predictions_path: Path,
    diagnostics_path: Path,
) -> list[dict[str, object]]:
    truth_rows = {
        row["case_id"]: row
        for row in csv.DictReader(truth_path.open(newline="", encoding="utf-8"))
        if row.get("case_id")
    }
    predictions = {
        str(row["case_id"]): row
        for row in _read_jsonl(predictions_path)
        if row.get("case_id")
    }
    diagnostics = {
        str(row["case_id"]): row
        for row in _read_jsonl(diagnostics_path)
        if row.get("case_id")
    }
    missing_predictions = sorted(set(truth_rows) - set(predictions))
    missing_diagnostics = sorted(set(truth_rows) - set(diagnostics))
    if missing_predictions or missing_diagnostics:
        raise ValueError(
            "missing baseline rows: "
            f"predictions={missing_predictions[:5]} diagnostics={missing_diagnostics[:5]}"
        )

    manifest: list[dict[str, object]] = []
    for case_id in sorted(truth_rows):
        truth = truth_rows[case_id]
        prediction = predictions[case_id]
        diagnostic = diagnostics[case_id]
        baseline_status = str(
            (diagnostic.get("field_status") or {}).get("risk_flags", "missing")
        )
        baseline_value = _normalized_risk(prediction.get("risk_flags"))
        truth_value = _normalized_risk(truth.get("risk_flags"))
        if truth_value == "unresolved":
            raise ValueError(f"truth risk is outside the closed vocabulary: {case_id}")
        blocking_unknowns = diagnostic.get("blocking_unknowns") or []
        if not isinstance(blocking_unknowns, list):
            blocking_unknowns = []
        baseline_adjudication = str(prediction.get("adjudication", ""))
        manifest.append(
            {
                "case_id": case_id,
                "pdf_name": str(diagnostic.get("pdf_name") or f"{case_id}.pdf"),
                "fold": _fold(case_id),
                "baseline_risk_value": baseline_value,
                "baseline_risk_status": baseline_status,
                "truth_risk_value": truth_value,
                "category": _category(baseline_status, baseline_value, truth_value),
                "baseline_adjudication": baseline_adjudication,
                "truth_adjudication": str(truth.get("adjudication", "")),
                "risk_is_only_blocking_unknown": (
                    baseline_adjudication == "NEEDS_REVIEW"
                    and blocking_unknowns == ["risk_flags:missing"]
                ),
            }
        )
    if len(manifest) != 1000:
        raise ValueError(f"expected exactly 1,000 cases, got {len(manifest)}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = build_manifest(args.truth, args.predictions, args.diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
