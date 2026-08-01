from __future__ import annotations

from mib_pipeline.types import (
    AdjudicationResult,
    ResolvedAdjudicationEvidence,
    ResolvedField,
)

REVOKED_SPONSORS = {"SPN-0007", "SPN-0139", "SPN-4040"}
HARD_DENIAL_FLAGS = {
    "memory_tampering",
    "planetary_embargo",
    "active_warrant",
    "biohazard_red",
}
REVIEW_FLAGS = {
    "identity_conflict",
    "sponsor_mismatch",
    "illegible_biometrics",
    "rescinded_denial",
}
CRITICAL_FIELDS = (
    "case_id",
    "visa_class",
    "fee_status",
    "risk_flags",
    "arrival_date",
)


def _split_flags(value: str | None) -> set[str]:
    if not value or value.casefold() in {"none", "null", "unknown", ""}:
        return set()
    return {part.strip() for part in value.split("|") if part.strip()}


def _status(fields: dict[str, ResolvedField], name: str) -> str:
    return fields.get(name, ResolvedField(field=name, value=None, chosen=None)).status


def _value(fields: dict[str, ResolvedField], name: str) -> str | None:
    resolved = fields.get(name)
    return resolved.value if resolved else None


def _trusted_active_case_field(
    fields: dict[str, ResolvedField],
    name: str,
    *,
    document_types: set[str],
) -> bool:
    case_id = _value(fields, "case_id")
    resolved = fields.get(name)
    chosen = resolved.chosen if resolved is not None else None
    return bool(
        case_id
        and resolved is not None
        and resolved.status == "resolved"
        and chosen is not None
        and chosen.visible
        and chosen.trust_tier > 0
        and chosen.case_id == case_id
        and chosen.document_type in document_types
        and "active_case_page_exact" in chosen.warnings
    )


def _possible_diplomatic_exception(fields: dict[str, ResolvedField]) -> bool:
    """A trusted waiver plus unresolved visa cannot exclude DIP-1 safely."""
    return bool(
        _status(fields, "visa_class") != "resolved"
        and _status(fields, "fee_status") == "resolved"
        and _value(fields, "fee_status") == "waived"
        and _trusted_active_case_field(
            fields,
            "fee_status",
            document_types={"fee_receipt"},
        )
    )


def _trusted_unpaid_fee(fields: dict[str, ResolvedField]) -> bool:
    fee = fields.get("fee_status")
    case_id = _value(fields, "case_id")
    if (
        fee is None
        or fee.status != "resolved"
        or fee.value != "unpaid"
        or fee.chosen is None
    ):
        return False
    supporting_candidates = [fee.chosen, *fee.alternatives]
    return any(
        candidate.visible
        and candidate.normalized_value == "unpaid"
        and candidate.document_type == "fee_receipt"
        and candidate.extraction_method
        in {"fee_receipt_effective", "fee_receipt_status"}
        and candidate.case_id is not None
        and candidate.case_id == case_id
        and candidate.extraction_confidence >= 0.6
        for candidate in supporting_candidates
    )


def adjudicate(
    fields: dict[str, ResolvedField],
    adjudication_evidence: ResolvedAdjudicationEvidence | None = None,
) -> AdjudicationResult:
    """Conservative public-rule adjudication. Never defaults to APPROVED."""
    triggered: list[str] = []
    unknowns: list[str] = []
    contradictions: list[str] = []
    risk_checks: dict[str, bool | None] = {
        "hard_denial_flag": None,
        "revoked_sponsor": None,
        "unpaid_fee": None,
        "transit_work": None,
    }

    for name in CRITICAL_FIELDS:
        status = _status(fields, name)
        if status in {"missing", "untrusted_only", "illegible"}:
            unknowns.append(f"{name}:{status}")
        elif status == "conflicting":
            contradictions.append(name)

    # A visible Manual Adjudicator Note is the highest-precedence evidence in
    # the public field manual. Resolve it before lower-tier field rules.
    if adjudication_evidence is not None:
        if (
            adjudication_evidence.status == "resolved"
            and adjudication_evidence.decision is not None
            and adjudication_evidence.chosen is not None
        ):
            decision = adjudication_evidence.decision
            chosen = adjudication_evidence.chosen
            triggered.append(f"MANUAL_FINDING:{decision}")
            return AdjudicationResult(
                decision=decision,
                confidence=0.97 if chosen.source_type not in {"tesseract", "rapidocr"} else 0.9,
                triggered_rules=triggered,
                blocking_unknowns=unknowns,
                contradictions=contradictions,
                catastrophic_risk_checks=risk_checks,
            )
        if adjudication_evidence.status == "conflicting":
            contradictions.append("manual_adjudication_finding")
            triggered.append("MANUAL_FINDING_CONFLICT")
            return AdjudicationResult(
                decision="NEEDS_REVIEW",
                confidence=0.72,
                triggered_rules=triggered,
                blocking_unknowns=unknowns,
                contradictions=contradictions,
                catastrophic_risk_checks=risk_checks,
            )

    visa = _value(fields, "visa_class")
    sponsor = _value(fields, "sponsor_id")
    fee = _value(fields, "fee_status")
    flags = _split_flags(_value(fields, "risk_flags"))
    risk_status = _status(fields, "risk_flags")

    hard_flags = flags & HARD_DENIAL_FLAGS
    review_flags = flags & REVIEW_FLAGS
    if hard_flags and risk_status == "resolved":
        risk_checks["hard_denial_flag"] = True
        triggered.append(f"RISK_HARD_DENIAL:{'|'.join(sorted(hard_flags))}")
        return AdjudicationResult(
            decision="DENIED",
            confidence=0.93,
            triggered_rules=triggered,
            blocking_unknowns=unknowns,
            contradictions=contradictions,
            catastrophic_risk_checks=risk_checks,
        )
    if hard_flags:
        # Flags present but not cleanly resolved → review, not denial/approval.
        unknowns.append("risk_flags:untrusted_or_conflict")

    if visa != "DIP-1":
        if sponsor is None or _status(fields, "sponsor_id") != "resolved":
            unknowns.append("sponsor_id:required")
        elif sponsor in REVOKED_SPONSORS and not _trusted_active_case_field(
            fields,
            "sponsor_id",
            document_types={"intake_form", "sponsor_attestation", "unclassified"},
        ):
            unknowns.append("revoked_sponsor_provenance_unverified")
        elif sponsor in REVOKED_SPONSORS and _possible_diplomatic_exception(fields):
            unknowns.append("possible_diplomatic_exception:waived_fee")
        elif sponsor in REVOKED_SPONSORS:
            risk_checks["revoked_sponsor"] = True
            triggered.append(f"SPONSOR_REVOKED:{sponsor}")
            return AdjudicationResult(
                decision="DENIED",
                confidence=0.92,
                triggered_rules=triggered,
                blocking_unknowns=unknowns,
                contradictions=contradictions,
                catastrophic_risk_checks=risk_checks,
            )

    if fee == "unpaid" and _trusted_unpaid_fee(fields):
        risk_checks["unpaid_fee"] = True
        triggered.append("FEE_UNPAID")
        return AdjudicationResult(
            decision="DENIED",
            confidence=0.9,
            triggered_rules=triggered,
            blocking_unknowns=unknowns,
            contradictions=contradictions,
            catastrophic_risk_checks=risk_checks,
        )
    if fee == "unpaid":
        unknowns.append("fee_unpaid_provenance_unverified")

    if fee == "waived" and visa != "DIP-1":
        # Hardship waiver may exist; without reliable note detection, review.
        unknowns.append("fee_waiver_basis_unverified")

    if fee == "unknown" or _status(fields, "fee_status") != "resolved":
        unknowns.append("fee_status:unresolved")

    if visa == "TRANSIT-7":
        transit_provenance = _trusted_active_case_field(
            fields,
            "visa_class",
            document_types={"intake_form"},
        )
        transit_rescission_conflict = bool(
            "rescinded_denial" in review_flags
            and fields["visa_class"].chosen is not None
            and fields["visa_class"].chosen.source_type in {"tesseract", "rapidocr"}
        )
        if not transit_provenance:
            unknowns.append("transit_only_provenance_unverified")
        elif transit_rescission_conflict:
            unknowns.append("transit_only_ocr_conflicts_with_rescission")
        else:
            risk_checks["transit_work"] = True
            triggered.append("TRANSIT_ONLY_DENY")
            return AdjudicationResult(
                decision="DENIED",
                confidence=0.88,
                triggered_rules=triggered,
                blocking_unknowns=unknowns,
                contradictions=contradictions,
                catastrophic_risk_checks=risk_checks,
            )

    if review_flags:
        triggered.append(f"REVIEW_FLAGS:{'|'.join(sorted(review_flags))}")
        return AdjudicationResult(
            decision="NEEDS_REVIEW",
            confidence=0.84,
            triggered_rules=triggered,
            blocking_unknowns=unknowns,
            contradictions=contradictions,
            catastrophic_risk_checks=risk_checks,
        )

    if contradictions or unknowns:
        triggered.append("UNCERTAINTY_GATE")
        return AdjudicationResult(
            decision="NEEDS_REVIEW",
            confidence=0.62 if contradictions else 0.7,
            triggered_rules=triggered,
            blocking_unknowns=unknowns,
            contradictions=contradictions,
            catastrophic_risk_checks=risk_checks,
        )

    # Approval is residual only after required trusted evidence is complete.
    required_ok = all(
        _status(fields, name) == "resolved" and _value(fields, name)
        for name in (
            "case_id",
            "applicant_name",
            "species_code",
            "home_world",
            "visa_class",
            "arrival_date",
            "declared_purpose",
            "risk_flags",
            "fee_status",
        )
    )
    sponsor_ok = visa == "DIP-1" or (
        _status(fields, "sponsor_id") == "resolved" and sponsor not in REVOKED_SPONSORS
    )
    fee_ok = fee in {"paid", "waived"} and not (
        fee == "waived" and visa != "DIP-1"
    )
    no_hard_risk = not hard_flags and risk_status == "resolved"

    if required_ok and sponsor_ok and fee_ok and no_hard_risk:
        triggered.append("APPROVE_RESIDUAL")
        return AdjudicationResult(
            decision="APPROVED",
            confidence=0.86,
            triggered_rules=triggered,
            blocking_unknowns=unknowns,
            contradictions=contradictions,
            catastrophic_risk_checks=risk_checks,
        )

    triggered.append("SAFE_DEFAULT_REVIEW")
    return AdjudicationResult(
        decision="NEEDS_REVIEW",
        confidence=0.55,
        triggered_rules=triggered,
        blocking_unknowns=unknowns or ["incomplete_approval_preconditions"],
        contradictions=contradictions,
        catastrophic_risk_checks=risk_checks,
    )
