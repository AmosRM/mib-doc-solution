from mib_pipeline.confidence.heuristic import (
    calibrate_confidence,
    confidence_pathway,
)
from mib_pipeline.types import AdjudicationResult


def _result(decision: str, *rules: str) -> AdjudicationResult:
    return AdjudicationResult(  # type: ignore[arg-type]
        decision=decision,
        confidence=0.55,
        triggered_rules=list(rules),
    )


def test_manual_findings_receive_highest_bounded_confidence():
    result = _result("NEEDS_REVIEW", "MANUAL_FINDING:NEEDS_REVIEW")
    assert confidence_pathway(result) == "manual_finding"
    assert calibrate_confidence(result) == 0.99


def test_approval_guard_review_is_distinct_from_uncertainty_review():
    guarded = _result(
        "NEEDS_REVIEW",
        "APPROVE_RESIDUAL",
        "OCR_PURPOSE_APPROVAL_GUARD",
    )
    uncertain = _result("NEEDS_REVIEW", "UNCERTAINTY_GATE")

    assert confidence_pathway(guarded) == "approval_guard_review"
    assert calibrate_confidence(guarded) == 0.15
    assert confidence_pathway(uncertain) == "uncertainty_review"
    assert calibrate_confidence(uncertain) == 0.30


def test_review_flags_and_hard_decisions_use_separate_rates():
    review = _result("NEEDS_REVIEW", "REVIEW_FLAGS:identity_conflict")
    denied = _result("DENIED", "RISK_HARD_DENIAL:active_warrant")
    approved = _result("APPROVED", "APPROVE_RESIDUAL")

    assert calibrate_confidence(review) == 0.85
    assert calibrate_confidence(denied) == 0.97
    assert calibrate_confidence(approved) == 0.97
