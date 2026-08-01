#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from mib_pipeline.confidence.heuristic import PATHWAY_CONFIDENCE


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _pathway(decision: str, rules: list[str]) -> str:
    if any(rule.startswith("MANUAL_FINDING:") for rule in rules):
        return "manual_finding"
    if decision == "APPROVED":
        return "approved"
    if decision == "DENIED":
        return "denied"
    if any(rule.startswith("REVIEW_FLAGS:") for rule in rules):
        return "review_flags"
    if any(
        rule
        in {
            "OCR_PURPOSE_APPROVAL_GUARD",
            "CATASTROPHIC_APPROVAL_GUARD",
            "UNRESOLVED_SPONSOR_LETTER_GUARD",
            "EXPLICIT_UNREADABLE_CRITICAL_GUARD",
            "POTENTIALLY_STALE_ARRIVAL_GUARD",
        }
        for rule in rules
    ):
        return "approval_guard_review"
    if "SAFE_DEFAULT_REVIEW" in rules:
        return "safe_default_review"
    return "uncertainty_review"


def _brier(rows: list[dict[str, object]], key: str) -> float:
    return sum(
        (float(row[key]) - float(row["correct"])) ** 2 for row in rows
    ) / len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--case-scores", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    predictions = {
        str(row["case_id"]): row for row in _read_jsonl(args.predictions)
    }
    scores = {
        str(row["case_id"]): row for row in _read_jsonl(args.case_scores)
    }
    diagnostics = {
        str(row["case_id"]): row for row in _read_jsonl(args.diagnostics)
    }

    rows: list[dict[str, object]] = []
    for case_id, prediction in predictions.items():
        rules = [
            str(rule)
            for rule in diagnostics[case_id].get("triggered_rules", [])
        ]
        pathway = _pathway(str(prediction["adjudication"]), rules)
        score = scores[case_id]
        rows.append(
            {
                "case_id": case_id,
                "pathway": pathway,
                "current": float(prediction["confidence"]),
                "fixed": PATHWAY_CONFIDENCE[pathway],
                "correct": int(
                    score["truth_adjudication"] == score["pred_adjudication"]
                ),
            }
        )

    for row in rows:
        case_number = int(str(row["case_id"]).rsplit("-", 1)[1])
        fold = case_number % args.folds
        training = [
            candidate
            for candidate in rows
            if int(str(candidate["case_id"]).rsplit("-", 1)[1]) % args.folds
            != fold
            and candidate["pathway"] == row["pathway"]
        ]
        observed = sum(int(candidate["correct"]) for candidate in training) / len(
            training
        )
        row["oof_empirical"] = min(0.99, max(0.01, observed))

    by_pathway: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_pathway[str(row["pathway"])].append(row)
    reliability = []
    for pathway, group in sorted(by_pathway.items()):
        reliability.append(
            {
                "pathway": pathway,
                "count": len(group),
                "correct": sum(int(row["correct"]) for row in group),
                "observed_accuracy": round(
                    sum(int(row["correct"]) for row in group) / len(group),
                    6,
                ),
                "mean_current_confidence": round(
                    sum(float(row["current"]) for row in group) / len(group),
                    6,
                ),
                "fixed_confidence": PATHWAY_CONFIDENCE[pathway],
            }
        )

    current_brier = _brier(rows, "current")
    fixed_brier = _brier(rows, "fixed")
    oof_brier = _brier(rows, "oof_empirical")
    report = {
        "cases": len(rows),
        "folds": args.folds,
        "split": "case_number_modulo_folds",
        "current_brier": round(current_brier, 8),
        "fixed_mapping_brier": round(fixed_brier, 8),
        "oof_empirical_brier": round(oof_brier, 8),
        "current_calibration_points": round(20 * (1 - 2 * current_brier), 6),
        "fixed_mapping_calibration_points": round(
            20 * (1 - 2 * fixed_brier),
            6,
        ),
        "oof_empirical_calibration_points": round(
            20 * (1 - 2 * oof_brier),
            6,
        ),
        "mapping": PATHWAY_CONFIDENCE,
        "reliability": reliability,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
