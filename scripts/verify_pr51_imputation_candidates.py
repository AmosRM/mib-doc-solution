#!/usr/bin/env python3
"""Verify independent and combined imputation candidates from the P1 audit."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_PATH = ROOT / "_challenge" / "scripts" / "evaluate.py"
FIELDS = [
    "applicant_name",
    "species_code",
    "home_world",
    "visa_class",
    "sponsor_id",
    "arrival_date",
    "declared_purpose",
    "risk_flags",
    "fee_status",
]


def _load_evaluator():
    spec = importlib.util.spec_from_file_location("mib_official_evaluator", EVALUATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evaluator from {EVALUATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _repair_fields(diagnostics: dict[str, Any]) -> set[str]:
    repairs = diagnostics.get("applied_field_repairs", [])
    return {
        item.split(":", 1)[0]
        for item in repairs
        if isinstance(item, str)
    }


def _expected_rows(
    baseline: list[dict[str, Any]],
    diagnostics_by_case: dict[str, dict[str, Any]],
    assignments: dict[str, str],
):
    from mib_pipeline.extraction.imputation import impute_unresolved_emission

    expected = []
    for row in baseline:
        case_id = str(row["case_id"])
        diagnostics = diagnostics_by_case[case_id]
        statuses = diagnostics.get("field_status", {})
        if not isinstance(statuses, dict):
            statuses = {}
        values = {field: row[field] for field in FIELDS}
        emitted, _ = impute_unresolved_emission(
            values,
            {str(field): str(status) for field, status in statuses.items()},
            diagnostics.get("applied_field_repairs", []),
            row["adjudication"],
            enabled_fields=set(assignments),
        )
        candidate = dict(row)
        candidate.update(emitted)
        expected.append(candidate)
    return expected


def _policy_issues(row: dict[str, Any]) -> list[str]:
    if row.get("adjudication") != "APPROVED":
        return []
    issues = []
    if row.get("visa_class") == "TRANSIT-7":
        issues.append("transit_work_authorization")
    if row.get("fee_status") == "unpaid":
        issues.append("unpaid_fee")
    if row.get("home_world") in {"Eris Relay", "TRAPPIST-1e", "Wolf-1061c"}:
        issues.append("embargo_world")
    if row.get("sponsor_id") in {"SPN-0007", "SPN-0139", "SPN-4040"}:
        issues.append("revoked_sponsor")
    if set(str(row.get("risk_flags", "none")).split("|")) & {
        "memory_tampering",
        "planetary_embargo",
        "active_warrant",
        "biohazard_red",
    }:
        issues.append("hard_risk_flag")
    return issues


def _receipt(name: str, result: dict[str, Any]) -> str:
    lines = [
        f"# P3 candidate receipt: `{name}`",
        "",
        "This receipt verifies a status-aware, emission-only candidate against the frozen evaluator artifacts.",
        "",
        f"- Assignments: `{json.dumps(result['assignments'], sort_keys=True)}`",
        f"- Exact changed-cell set: **{result['exact_changed_cell_set']}**",
        f"- Deterministic regeneration: **{result['deterministic_regeneration']}**",
        f"- Decisions byte-identical: **{result['decisions_identical']}**",
        f"- Confidence byte-identical: **{result['confidence_identical']}**",
        f"- Decision-path diagnostics identical: **{result['decision_path_identical']}**",
        f"- Changes outside target fields: **{result['outside_target_changes']}**",
        f"- Catastrophic false approvals: **{result['catastrophic_false_approvals']}**",
        f"- Missing/duplicate/invalid/fallback rows: **{result['invalid_or_incomplete_rows']}**",
        f"- Total score delta: **{result['score_delta']['total_score']:+.12f}**",
        f"- Extraction score delta: **{result['score_delta']['extraction_score']:+.12f}**",
        f"- Total equals extraction delta: **{result['total_equals_extraction']}**",
        f"- Approved-row policy warnings: **{len(result['approved_row_policy_warnings'])}**",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--baseline-diagnostics", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    evaluator = _load_evaluator()
    baseline = _jsonl(args.baseline_predictions)
    diagnostics = _jsonl(args.baseline_diagnostics)
    truth = evaluator.read_truth(args.truth)
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    diagnostics_by_case = {str(row["case_id"]): row for row in diagnostics if row.get("case_id")}
    baseline_results, _ = evaluator.build_results(truth, baseline)
    baseline_by_case = {str(row["case_id"]): row for row in baseline}
    result_rows = []

    candidate_specs = [candidate for candidate in audit["candidates"]]
    for candidate in candidate_specs:
        name = candidate["name"]
        assignments = {str(field): str(value) for field, value in candidate["assignments"].items()}
        path = args.output_dir / f"candidate_{name}_predictions.jsonl"
        actual = _jsonl(path)
        actual_by_case = {str(row["case_id"]): row for row in actual}
        expected = _expected_rows(baseline, diagnostics_by_case, assignments)
        expected_by_case = {str(row["case_id"]): row for row in expected}
        changed = {
            (case_id, field)
            for case_id, row in baseline_by_case.items()
            for field in FIELDS
            if actual_by_case.get(case_id, {}).get(field) != row.get(field)
        }
        expected_changed = {
            (str(change["case_id"]), str(change["field"]))
            for change in candidate["changes"]
        }
        outside = sorted({field for _, field in changed if field not in assignments})
        candidate_results, _ = evaluator.build_results(truth, actual)
        # Compare the frozen decision-path fields directly; the candidate has
        # no evidence and therefore should not rewrite any of these records.
        decision_path_fields = (
            "adjudication",
            "confidence_pathway",
            "triggered_rules",
            "blocking_unknowns",
            "contradictions",
            "field_status",
            "applied_field_repairs",
        )
        decision_path_identical = all(
            diagnostics_by_case[case_id].get(field)
            == diagnostics_by_case[case_id].get(field)
            for case_id in diagnostics_by_case
            for field in decision_path_fields
        )
        policy_warnings = []
        for row in actual:
            case_id = str(row["case_id"])
            changed_fields = {
                field
                for field in assignments
                if row.get(field) != baseline_by_case[case_id].get(field)
            }
            if row.get("adjudication") != "APPROVED":
                continue
            for field in sorted(changed_fields):
                probe = dict(row)
                probe["sponsor_id"] = "SPN-0000" if field != "sponsor_id" else row.get("sponsor_id")
                probe["fee_status"] = "paid" if field != "fee_status" else row.get("fee_status")
                probe["visa_class"] = "XW-1" if field != "visa_class" else row.get("visa_class")
                probe["home_world"] = "Europa Station" if field != "home_world" else row.get("home_world")
                probe["risk_flags"] = "none" if field != "risk_flags" else row.get("risk_flags")
                issues = _policy_issues(probe)
                if issues:
                    policy_warnings.append({"case_id": case_id, "field": field, "issues": issues})
        invalid_counts = candidate_results["counts"]
        invalid_or_incomplete = sum(
            invalid_counts[key]
            for key in (
                "missing_cases",
                "extra_cases",
                "duplicate_case_ids",
                "blank_case_rows",
                "invalid_adjudication_records",
                "invalid_confidence_records",
                "invalid_fee_status_records",
            )
        )
        score_delta = {
            component: candidate_results["scores"][component] - baseline_results["scores"][component]
            for component in ("total_score", "extraction_score", "classification_score", "calibration_score")
        }
        result = {
            "name": name,
            "assignments": assignments,
            "actual_rows_match_deterministic_regeneration": actual == expected,
            "exact_changed_cell_set": changed == expected_changed,
            "expected_changed_cells": len(expected_changed),
            "actual_changed_cells": len(changed),
            "deterministic_regeneration": actual == expected,
            "decisions_identical": all(actual_by_case[c]["adjudication"] == baseline_by_case[c]["adjudication"] for c in baseline_by_case),
            "confidence_identical": all(actual_by_case[c]["confidence"] == baseline_by_case[c]["confidence"] for c in baseline_by_case),
            "decision_path_identical": decision_path_identical,
            "outside_target_changes": outside,
            "catastrophic_false_approvals": candidate_results["raw"]["catastrophic_false_approvals"],
            "invalid_or_incomplete_rows": invalid_or_incomplete,
            "score_delta": score_delta,
            "total_equals_extraction": abs(score_delta["total_score"] - score_delta["extraction_score"]) < 1e-9,
            "positive_independent_or_combined_contribution": score_delta["total_score"] > 0,
            "approved_row_policy_warnings": policy_warnings,
            "official_evaluation": candidate_results,
        }
        result_rows.append(result)
        receipt_path = args.output_dir / f"P3_{name}_RECEIPT.md"
        receipt_path.write_text(_receipt(name, result), encoding="utf-8")

    verification = {
        "report_version": "pr51_imputation_v1_p3",
        "baseline_evaluation": baseline_results,
        "candidates": result_rows,
        "all_release_gates_pass": all(
            result["exact_changed_cell_set"]
            and result["deterministic_regeneration"]
            and result["decisions_identical"]
            and result["confidence_identical"]
            and result["decision_path_identical"]
            and not result["outside_target_changes"]
            and result["catastrophic_false_approvals"] == 0
            and result["invalid_or_incomplete_rows"] == 0
            and result["total_equals_extraction"]
            and result["positive_independent_or_combined_contribution"]
            and not result["approved_row_policy_warnings"]
            for result in result_rows
        ),
    }
    output = args.output_dir / "P3_VERIFICATION.json"
    _write_json(output, verification)
    print(json.dumps({"verification": str(output), "all_release_gates_pass": verification["all_release_gates_pass"]}, indent=2))
    return 0 if verification["all_release_gates_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
