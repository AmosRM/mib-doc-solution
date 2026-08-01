from __future__ import annotations

from mib_pipeline.types import AdjudicationResult, ResolvedField

PATHWAY_CONFIDENCE = {
    "manual_finding": 0.99,
    "approved": 0.97,
    "denied": 0.97,
    "review_flags": 0.85,
    "uncertainty_review": 0.30,
    "safe_default_review": 0.20,
    "approval_guard_review": 0.15,
}

_APPROVAL_GUARD_RULES = {
    "OCR_PURPOSE_APPROVAL_GUARD",
    "CATASTROPHIC_APPROVAL_GUARD",
    "UNRESOLVED_SPONSOR_LETTER_GUARD",
    "EXPLICIT_UNREADABLE_CRITICAL_GUARD",
    "POTENTIALLY_STALE_ARRIVAL_GUARD",
}


def score_confidence(
    adjudication: AdjudicationResult,
    fields: dict[str, ResolvedField],
    *,
    used_ocr: bool,
) -> float:
    """Deterministic heuristic confidence for adjudication correctness."""
    score = adjudication.confidence

    missing_critical = sum(
        1
        for name in ("case_id", "risk_flags", "fee_status", "visa_class", "arrival_date")
        if fields.get(name) is None or fields[name].status != "resolved"
    )
    score -= 0.06 * missing_critical
    score -= 0.08 * len(adjudication.contradictions)
    score -= 0.04 * len(adjudication.blocking_unknowns)
    if used_ocr:
        score -= 0.05
    if "APPROVE_RESIDUAL" in adjudication.triggered_rules:
        score += 0.02
    if adjudication.decision == "DENIED" and any(
        rule.startswith("RISK_HARD_DENIAL") or rule.startswith("SPONSOR_REVOKED")
        for rule in adjudication.triggered_rules
    ):
        score += 0.04

    return round(float(max(0.01, min(0.99, score))), 4)


def confidence_pathway(adjudication: AdjudicationResult) -> str:
    """Return a stable calibration group derived only from decision evidence."""
    rules = adjudication.triggered_rules
    if any(rule.startswith("MANUAL_FINDING:") for rule in rules):
        return "manual_finding"
    if adjudication.decision == "APPROVED":
        return "approved"
    if adjudication.decision == "DENIED":
        return "denied"
    if any(rule.startswith("REVIEW_FLAGS:") for rule in rules):
        return "review_flags"
    if any(rule in _APPROVAL_GUARD_RULES for rule in rules):
        return "approval_guard_review"
    if "SAFE_DEFAULT_REVIEW" in rules:
        return "safe_default_review"
    return "uncertainty_review"


def calibrate_confidence(adjudication: AdjudicationResult) -> float:
    """Apply the bounded pathway mapping accepted by out-of-fold validation."""
    return PATHWAY_CONFIDENCE[confidence_pathway(adjudication)]
