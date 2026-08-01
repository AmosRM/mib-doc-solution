#!/usr/bin/env python3
"""Audit status-aware emission imputation against the frozen public baseline.

This is a development-only analysis tool.  It reads labels to measure
counterfactual score changes, but the labels and affected case IDs it emits
never belong in the runtime pipeline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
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

SCHEMA_PLACEHOLDERS = {
    "applicant_name": "unknown",
    "species_code": "unknown",
    "home_world": "unknown",
    "visa_class": "unknown",
    "sponsor_id": "SPN-0000",
    "arrival_date": "1900-01-01",
    "declared_purpose": "unknown",
    "risk_flags": "none",
    "fee_status": "unknown",
}

ALLOWED_MODES = {
    "fee_status": "paid",
    "visa_class": "MED-3",
    "declared_purpose": "reactor maintenance",
    "home_world": "Luyten-b",
    "species_code": "TRIANGULAN",
}

EXCLUDED_MODE_FIELDS = {
    "arrival_date": "experimental_time_sensitive",
    "sponsor_id": "expected_rejection_revoked_mode",
    "applicant_name": "expected_rejection_zero_gain",
    "risk_flags": "never_infer_none",
}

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

REVOKED_SPONSORS = {
    "SPN-0007",
    "SPN-0139",
    "SPN-4040",
}
EMBARGOED_WORLDS = {
    "Eris Relay",
    "TRAPPIST-1e",
    "Wolf-1061c",
}
HARD_DENIAL_FLAGS = {
    "memory_tampering",
    "planetary_embargo",
    "active_warrant",
    "biohazard_red",
}


def _load_evaluator():
    spec = importlib.util.spec_from_file_location("mib_official_evaluator", EVALUATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evaluator from {EVALUATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected an object")
        rows.append(value)
    return rows


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_truth(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["case_id"]: row
            for row in csv.DictReader(handle)
            if row.get("case_id")
        }


def _normalize(value: object) -> str:
    return " ".join(str(value or "").strip().split()).casefold()


def _field_matches(evaluator: Any, field: str, truth: dict[str, str], prediction: dict[str, Any]) -> bool:
    return evaluator.field_match(field, truth, prediction)


def _repair_fields(diagnostics: dict[str, Any]) -> set[str]:
    fields = set()
    repairs = diagnostics.get("applied_field_repairs", [])
    if not isinstance(repairs, list):
        return fields
    for repair in repairs:
        if isinstance(repair, str):
            fields.add(repair.split(":", 1)[0])
        elif isinstance(repair, dict) and isinstance(repair.get("field"), str):
            fields.add(repair["field"])
    return fields


def _eligibility(
    field: str,
    prediction: dict[str, Any],
    diagnostics: dict[str, Any],
) -> tuple[bool, str]:
    status = str(diagnostics.get("field_status", {}).get(field, "missing"))
    value = prediction.get(field)
    placeholder = SCHEMA_PLACEHOLDERS[field]
    if status == "resolved":
        return False, "resolved_value_or_literal_placeholder"
    if value != placeholder:
        if field in _repair_fields(diagnostics):
            return False, "visible_evidence_repair"
        return False, "unresolved_nonplaceholder_output"
    return True, "unresolved_placeholder"


def _policy_issues(field: str, value: str) -> list[str]:
    normalized = _normalize(value)
    issues = []
    if field == "sponsor_id" and value in REVOKED_SPONSORS:
        issues.append("revoked_sponsor")
    if field == "visa_class" and value == "TRANSIT-7":
        issues.append("transit_work_authorization")
    if field == "fee_status" and value == "unpaid":
        issues.append("unpaid_fee")
    if field == "home_world" and normalized in {_normalize(world) for world in EMBARGOED_WORLDS}:
        issues.append("embargo_world")
    if field == "risk_flags":
        flags = {part.strip() for part in normalized.split("|") if part.strip()}
        if flags & HARD_DENIAL_FLAGS:
            issues.append("hard_risk_flag")
    return issues


def _mode_table(
    truth_rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    table = {}
    for field in FIELDS:
        counts = Counter(str(row.get(field, "")) for row in truth_rows)
        emitted_counts = Counter(str(row.get(field, "")) for row in predictions)
        placeholder = SCHEMA_PLACEHOLDERS[field]
        mode, mode_count = counts.most_common(1)[0]
        table[field] = {
            "mode": mode,
            "mode_count": mode_count,
            "distinct_values": len(counts),
            "mode_source": "public_truth_labels_development_only",
            "top_values": [
                {"value": value, "count": count}
                for value, count in counts.most_common(10)
            ],
            "schema_placeholder": placeholder,
            "truth_placeholder_count": counts[placeholder],
            "emitted_placeholder_count": emitted_counts[placeholder],
        }
    return table


def _status_table(
    predictions: list[dict[str, Any]],
    diagnostics_by_case: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    result = {}
    for field in FIELDS:
        counts = Counter()
        examples = {}
        for prediction in predictions:
            case_id = str(prediction["case_id"])
            diagnostics = diagnostics_by_case[case_id]
            if prediction.get(field) != SCHEMA_PLACEHOLDERS[field]:
                continue
            eligible, reason = _eligibility(field, prediction, diagnostics)
            status = str(diagnostics.get("field_status", {}).get(field, "missing"))
            counts[status] += 1
            examples.setdefault(status, {"reason": reason, "case_ids": []})
            if len(examples[status]["case_ids"]) < 20:
                examples[status]["case_ids"].append(case_id)
            if not eligible:
                examples[status]["reason"] = reason
        result[field] = {
            "placeholder_status_counts": dict(sorted(counts.items())),
            "placeholder_status_examples": examples,
            "resolved_literal_placeholder_count": counts.get("resolved", 0),
            "eligible_unresolved_placeholder_count": sum(
                count for status, count in counts.items() if status != "resolved"
            ),
        }
    return result


def _group_summary(
    field: str,
    rows: list[dict[str, Any]],
    truth: dict[str, dict[str, str]],
    diagnostics_by_case: dict[str, dict[str, Any]],
    mode: str,
    evaluator: Any,
    group_key: str,
) -> dict[str, Any]:
    counts = Counter()
    affected = []
    raw_delta = 0
    for row in rows:
        case_id = str(row["case_id"])
        diagnostics = diagnostics_by_case[case_id]
        eligible, _ = _eligibility(field, row, diagnostics)
        if not eligible:
            continue
        group = str(row.get(group_key, diagnostics.get(group_key, "unknown")))
        counts["eligible"] += 1
        current_match = _field_matches(evaluator, field, truth[case_id], row)
        candidate = dict(row)
        candidate[field] = mode
        mode_match = _field_matches(evaluator, field, truth[case_id], candidate)
        counts["current_matches"] += int(current_match)
        counts["mode_matches"] += int(mode_match)
        counts["fixed"] += int(not current_match and mode_match)
        counts["broken"] += int(current_match and not mode_match)
        raw_delta += FIELD_WEIGHTS[field] * (int(mode_match) - int(current_match))
        if row[field] != mode:
            affected.append(case_id)
    return {
        "group": group_key,
        "groups": {
            group: {
                "eligible": 0,
                "current_matches": 0,
                "mode_matches": 0,
                "fixed": 0,
                "broken": 0,
                "affected_case_ids": [],
            }
            for group in sorted({
                str(row.get(group_key, diagnostics_by_case[str(row["case_id"])].get(group_key, "unknown")))
                for row in rows
            })
        },
        "total_raw_delta": raw_delta,
        "affected_case_ids": sorted(set(affected)),
    }


def _fill_candidate(
    predictions: list[dict[str, Any]],
    diagnostics_by_case: dict[str, dict[str, Any]],
    assignments: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidate_rows = []
    changes = []
    for row in predictions:
        candidate = dict(row)
        case_id = str(row["case_id"])
        diagnostics = diagnostics_by_case[case_id]
        for field, mode in assignments.items():
            eligible, reason = _eligibility(field, row, diagnostics)
            if not eligible:
                continue
            previous = candidate[field]
            candidate[field] = mode
            changes.append(
                {
                    "case_id": case_id,
                    "field": field,
                    "previous_placeholder": previous,
                    "emitted_mode": mode,
                    "original_resolver_status": diagnostics.get("field_status", {}).get(field),
                    "eligibility": reason,
                    "applied_field_repairs": diagnostics.get("applied_field_repairs", []),
                    "adjudication": row.get("adjudication"),
                    "confidence": row.get("confidence"),
                    "confidence_pathway": diagnostics.get("confidence_pathway"),
                }
            )
        candidate_rows.append(candidate)
    return candidate_rows, changes


def _candidate_report(
    name: str,
    assignments: dict[str, str],
    predictions: list[dict[str, Any]],
    diagnostics_by_case: dict[str, dict[str, Any]],
    truth: dict[str, dict[str, str]],
    evaluator: Any,
    baseline_results: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    candidate_rows, changes = _fill_candidate(predictions, diagnostics_by_case, assignments)
    candidate_results, _ = evaluator.build_results(truth, candidate_rows)
    by_field = {}
    for field, mode in assignments.items():
        eligible = []
        for row in predictions:
            if _eligibility(field, row, diagnostics_by_case[str(row["case_id"])])[0]:
                eligible.append(row)
        current_matches = sum(
            _field_matches(evaluator, field, truth[str(row["case_id"])], row)
            for row in eligible
        )
        mode_matches = sum(
            _field_matches(
                evaluator,
                field,
                truth[str(row["case_id"])],
                {**row, field: mode},
            )
            for row in eligible
        )
        fixed = sum(
            not _field_matches(evaluator, field, truth[str(row["case_id"])], row)
            and _field_matches(
                evaluator,
                field,
                truth[str(row["case_id"])],
                {**row, field: mode},
            )
            for row in eligible
        )
        broken = sum(
            _field_matches(evaluator, field, truth[str(row["case_id"])], row)
            and not _field_matches(
                evaluator,
                field,
                truth[str(row["case_id"])],
                {**row, field: mode},
            )
            for row in eligible
        )
        field_eval = {
            "eligible_unresolved_placeholders": len(eligible),
            "current_matches": current_matches,
            "mode_matches": mode_matches,
            "fixed": fixed,
            "broken": broken,
            "weighted_raw_delta": FIELD_WEIGHTS[field] * (mode_matches - current_matches),
            "affected_case_ids": sorted(
                str(row["case_id"])
                for row in eligible
                if row[field] != mode
            ),
        }
        by_field[field] = field_eval

    warnings = []
    for change in changes:
        issues = _policy_issues(change["field"], change["emitted_mode"])
        if change["adjudication"] == "APPROVED" and issues:
            warnings.append({**change, "policy_issues": issues})

    for group_key in ("adjudication", "confidence_pathway"):
        grouped = {}
        for change in changes:
            group = str(change.get(group_key) or diagnostics_by_case[change["case_id"]].get(group_key, "unknown"))
            grouped.setdefault(group, {"changed_cells": 0, "case_ids": []})
            grouped[group]["changed_cells"] += 1
            grouped[group]["case_ids"].append(change["case_id"])

    candidate_path = output_dir / f"candidate_{name}_predictions.jsonl"
    evaluation_path = output_dir / f"candidate_{name}_evaluation.json"
    _write_jsonl(candidate_path, candidate_rows)
    _write_json(evaluation_path, candidate_results)

    return {
        "name": name,
        "assignments": assignments,
        "official_evaluation": candidate_results,
        "score_delta": {
            component: candidate_results["scores"][component] - baseline_results["scores"][component]
            for component in ("total_score", "extraction_score", "classification_score", "calibration_score")
        },
        "by_field": by_field,
        "changed_cells": len(changes),
        "changed_case_ids": sorted({change["case_id"] for change in changes}),
        "changes": changes,
        "by_adjudication": {
            group: {
                "changed_cells": value["changed_cells"],
                "case_ids": sorted(set(value["case_ids"])),
            }
            for group, value in sorted(
                {
                    group: {
                        "changed_cells": sum(1 for change in changes if change.get("adjudication") == group),
                        "case_ids": [change["case_id"] for change in changes if change.get("adjudication") == group],
                    }
                    for group in {str(change.get("adjudication")) for change in changes}
                }.items()
            )
        },
        "by_confidence_pathway": {
            group: {
                "changed_cells": sum(1 for change in changes if change.get("confidence_pathway") == group),
                "case_ids": sorted({change["case_id"] for change in changes if change.get("confidence_pathway") == group}),
            }
            for group in sorted({str(change.get("confidence_pathway")) for change in changes})
        },
        "approved_row_policy_warnings": warnings,
        "paths": {
            "predictions": str(candidate_path),
            "evaluation": str(evaluation_path),
        },
    }


def _markdown(report: dict[str, Any]) -> str:
    baseline = report["baseline_evaluation"]
    lines = [
        "# PR #51 status-aware imputation audit",
        "",
        "This is a development-only, label-assisted counterfactual audit. Labels and affected case IDs are not runtime inputs.",
        "",
        "## Baseline reproduction",
        "",
        f"- Predictions: `{report['inputs']['predictions']}`",
        f"- Diagnostics: `{report['inputs']['diagnostics']}`",
        f"- Baseline evaluator reproduction: **{report['baseline_reproduced_exactly']}**",
        f"- Total: **{baseline['scores']['total_score']:.12f} / 150**",
        f"- Extraction: **{baseline['scores']['extraction_score']:.12f} / 50**",
        f"- Classification: **{baseline['scores']['classification_score']:.12f} / 80**",
        f"- Calibration: **{baseline['scores']['calibration_score']:.12f} / 20**",
        f"- Catastrophic false approvals: **{baseline['raw']['catastrophic_false_approvals']}**",
        "",
        "## Corpus modes and status-aware eligibility",
        "",
        "| Field | Mode | Mode count | Placeholder count | Unresolved eligible | Resolved literal placeholder |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for field in FIELDS:
        mode = report["corpus_modes"][field]
        status = report["placeholder_status"][field]
        lines.append(
            f"| `{field}` | `{mode['mode']}` | {mode['mode_count']} | {mode['emitted_placeholder_count']} | "
            f"{status['eligible_unresolved_placeholder_count']} | {status['resolved_literal_placeholder_count']} |"
        )
    lines += [
        "",
        "A field is eligible only when its emitted value is the schema placeholder, its resolver status is not `resolved`, and no visible-evidence repair supplied it. This preserves resolved literal `fee_status=unknown` and all existing repairs.",
        "",
        "## Independent candidates",
        "",
        "| Candidate | Changed cells | Fixed | Broken | Total delta | Extraction delta | Catastrophic false approvals |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for candidate in report["candidates"]:
        fixed = sum(value["fixed"] for value in candidate["by_field"].values())
        broken = sum(value["broken"] for value in candidate["by_field"].values())
        lines.append(
            f"| `{candidate['name']}` | {candidate['changed_cells']} | {fixed} | {broken} | "
            f"{candidate['score_delta']['total_score']:+.12f} | {candidate['score_delta']['extraction_score']:+.12f} | "
            f"{candidate['official_evaluation']['raw']['catastrophic_false_approvals']} |"
        )
    lines += [
        "",
        "The five allowed fields are measured independently and in one combined candidate. Arrival date, sponsor ID, applicant name, and risk flags remain excluded by policy; their experimental mode rows are reported only as analysis.",
        "",
        "## Safety and artifacts",
        "",
        "- Approved-row policy inconsistencies are listed in the JSON report; an empty list is required for a shippable candidate.",
        "- Candidate JSONL and evaluator receipts are retained beside this receipt for later P3 verification.",
        "- This audit does not change runtime behavior or enable the feature flag.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    evaluator = _load_evaluator()
    predictions = _read_jsonl(args.predictions)
    diagnostics = _read_jsonl(args.diagnostics)
    truth = _read_truth(args.truth)
    diagnostics_by_case = {
        str(row["case_id"]): row
        for row in diagnostics
        if row.get("case_id")
    }
    prediction_ids = [str(row.get("case_id", "")) for row in predictions]
    if len(predictions) != len(truth) or set(prediction_ids) != set(truth):
        raise SystemExit("predictions and truth do not have the same case-id set")
    if len(diagnostics_by_case) != len(predictions) or set(diagnostics_by_case) != set(prediction_ids):
        raise SystemExit("diagnostics and predictions do not have the same case-id set")

    truth_rows = truth
    baseline_results, _ = evaluator.build_results(truth_rows, predictions)
    frozen_evaluation_path = ROOT / "reports" / "risk_ocr_v4_train_baseline" / "evaluation.json"
    frozen_evaluation = json.loads(frozen_evaluation_path.read_text(encoding="utf-8"))
    baseline_reproduced_exactly = baseline_results == frozen_evaluation

    corpus_modes = _mode_table(list(truth.values()), predictions)
    placeholder_status = _status_table(predictions, diagnostics_by_case)
    candidates = []
    for field, mode in ALLOWED_MODES.items():
        candidates.append(
            _candidate_report(
                field,
                {field: mode},
                predictions,
                diagnostics_by_case,
                truth,
                evaluator,
                baseline_results,
                args.output_dir,
            )
        )
    candidates.append(
        _candidate_report(
            "combined_fee_visa_purpose_home_world_species",
            ALLOWED_MODES,
            predictions,
            diagnostics_by_case,
            truth,
            evaluator,
            baseline_results,
            args.output_dir,
        )
    )

    excluded = {}
    for field, reason in EXCLUDED_MODE_FIELDS.items():
        if field == "risk_flags":
            excluded[field] = {"status": "excluded", "reason": reason, "mode": None}
            continue
        mode = corpus_modes[field]["mode"]
        excluded[field] = {
            "status": "excluded",
            "reason": reason,
            "mode": mode,
            "counterfactual": _candidate_report(
                f"excluded_{field}",
                {field: mode},
                predictions,
                diagnostics_by_case,
                truth,
                evaluator,
                baseline_results,
                args.output_dir,
            ),
        }

    report = {
        "report_version": "pr51_imputation_v1",
        "purpose": "read_only_status_aware_emission_imputation_audit",
        "labels_used_only_for_development_analysis": True,
        "inputs": {
            "predictions": str(args.predictions),
            "predictions_sha256": _sha256(args.predictions),
            "diagnostics": str(args.diagnostics),
            "diagnostics_sha256": _sha256(args.diagnostics),
            "truth": str(args.truth),
            "truth_sha256": _sha256(args.truth),
            "frozen_evaluation": str(frozen_evaluation_path),
            "frozen_evaluation_sha256": _sha256(frozen_evaluation_path),
        },
        "baseline_reproduced_exactly": baseline_reproduced_exactly,
        "baseline_evaluation": baseline_results,
        "corpus_modes": corpus_modes,
        "placeholder_status": placeholder_status,
        "allowed_modes": ALLOWED_MODES,
        "candidates": candidates,
        "excluded_candidates": excluded,
        "requirements": {
            "risk_flags_never_imputed": True,
            "resolved_literal_unknown_preserved": True,
            "visible_repairs_preserved": True,
            "approved_policy_warnings_must_be_empty_for_acceptance": True,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "audit.json"
    receipt_path = args.output_dir / "AUDIT_RECEIPT.md"
    _write_json(json_path, report)
    receipt_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"audit_json": str(json_path), "receipt": str(receipt_path)}, indent=2))
    print(json.dumps(baseline_results["scores"], sort_keys=True))
    for candidate in candidates:
        print(candidate["name"], json.dumps(candidate["score_delta"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
