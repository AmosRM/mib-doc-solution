from mib_pipeline.adjudication.engine import adjudicate
from mib_pipeline.extraction.adjudication import (
    extract_adjudication_evidence,
    resolve_adjudication_evidence,
    verified_revoked_sponsor_ids,
)
from mib_pipeline.types import BoundingBox, ResolvedField, TextSpan


def _span(
    text: str,
    *,
    y: float,
    source: str = "native_pdf",
    confidence: float = 1.0,
    variant: str | None = None,
) -> TextSpan:
    return TextSpan(
        text=text,
        page_index=0,
        bbox=BoundingBox(50, y, 500, y + 12),
        source=source,  # type: ignore[arg-type]
        confidence=confidence,
        is_visible=True,
        visibility_reasons=((f"ocr_variant:{variant}",) if variant else ()),
    )


def _resolved(field: str, value: str) -> ResolvedField:
    return ResolvedField(field=field, value=value, chosen=None, status="resolved", confidence=0.9)


def _approval_fields() -> dict[str, ResolvedField]:
    return {
        "case_id": _resolved("case_id", "MIB-000127"),
        "applicant_name": _resolved("applicant_name", "Miratari Nexvara"),
        "species_code": _resolved("species_code", "KAIJU_MICRO"),
        "home_world": _resolved("home_world", "Titan Freeport"),
        "visa_class": _resolved("visa_class", "MED-3"),
        "sponsor_id": _resolved("sponsor_id", "SPN-2718"),
        "arrival_date": _resolved("arrival_date", "2026-03-12"),
        "declared_purpose": _resolved("declared_purpose", "xenobotany"),
        "risk_flags": _resolved("risk_flags", "none"),
        "fee_status": _resolved("fee_status", "paid"),
    }


def test_visible_manual_denial_overrides_residual_approval():
    spans = [
        _span("Manual Adjudicator Note", y=40),
        _span("Finding: DENIED", y=70),
        _span("Reason: Revoked sponsor: SPN-2718.", y=90),
        _span("Packet MIB-000127 / page 3", y=760),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    result = adjudicate(_approval_fields(), resolved)

    assert resolved.status == "resolved"
    assert resolved.decision == "DENIED"
    assert result.decision == "DENIED"
    assert result.triggered_rules == ["MANUAL_FINDING:DENIED"]


def test_native_manual_denial_establishes_revoked_sponsor_policy_fact():
    spans = [
        _span("Manual Adjudicator Note", y=40),
        _span("Finding: DENIED", y=70),
        _span("Reason: Revoked sponsor: SPN-9090.", y=90),
        _span("Packet MIB-000867 / page 1", y=760),
    ]
    candidates = extract_adjudication_evidence(
        spans,
        active_case_id="MIB-000867",
    )
    assert verified_revoked_sponsor_ids(candidates) == {"SPN-9090"}


def test_two_ocr_variants_establish_same_revoked_sponsor_policy_fact():
    spans = [
        _span(
            "Manual Adjudicator Note Finding: DENIED "
            "Reason: Revoked sponsor: SPN2718. Packet MIB-000127 / page 3",
            y=40,
            source="tesseract",
            variant="manual_sparse",
        ),
        _span(
            "Manual Adjudicator Note Finding: DENIED "
            "Reason: Revoked Sponsor: SPN.2718. Packet MIB-000127 / page 3",
            y=70,
            source="tesseract",
            variant="manual_top",
        ),
    ]
    candidates = extract_adjudication_evidence(
        spans,
        active_case_id="MIB-000127",
    )
    assert verified_revoked_sponsor_ids(candidates) == {"SPN-2718"}


def test_single_ocr_variant_cannot_establish_revoked_sponsor_policy_fact():
    spans = [
        _span(
            "Manual Adjudicator Note Finding: DENIED "
            "Reason: Revoked sponsor: SPN-2718. Packet MIB-000127 / page 3",
            y=40,
            source="tesseract",
            variant="manual_sparse",
        ),
    ]
    candidates = extract_adjudication_evidence(
        spans,
        active_case_id="MIB-000127",
    )
    assert verified_revoked_sponsor_ids(candidates) == set()


def test_competing_ocr_revocation_ids_fail_closed():
    spans = [
        _span(
            "Manual Adjudicator Note Finding: DENIED "
            "Reason: Revoked sponsor: SPN-2718. Packet MIB-000127 / page 3",
            y=40,
            source="tesseract",
            variant="manual_sparse",
        ),
        _span(
            "Manual Adjudicator Note Finding: DENIED "
            "Reason: Revoked sponsor: SPN-2778. Packet MIB-000127 / page 3",
            y=70,
            source="tesseract",
            variant="manual_top",
        ),
    ]
    candidates = extract_adjudication_evidence(
        spans,
        active_case_id="MIB-000127",
    )
    assert verified_revoked_sponsor_ids(candidates) == set()


def test_word_level_ocr_note_is_recognized():
    spans = [
        _span("Manual", y=40, source="tesseract", confidence=0.93),
        _span("Adjudicator", y=40, source="tesseract", confidence=0.91),
        _span("Note", y=40, source="tesseract", confidence=0.95),
        _span("Finding:", y=70, source="tesseract", confidence=0.9),
        _span("NEEDS_REVIEW", y=70, source="tesseract", confidence=0.88),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract", confidence=0.9),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )

    assert resolved.status == "resolved"
    assert resolved.decision == "NEEDS_REVIEW"
    assert resolved.chosen is not None
    assert resolved.chosen.source_type == "tesseract"


def test_word_level_ocr_note_allows_visible_separator_damage():
    spans = [
        _span("Manual", y=40, source="tesseract", confidence=0.93),
        _span("Adjudicator", y=40, source="tesseract", confidence=0.91),
        _span("—", y=40, source="tesseract", confidence=0.8),
        _span("Note", y=40, source="tesseract", confidence=0.95),
        _span("Finding:", y=70, source="tesseract", confidence=0.9),
        _span("DENIED", y=70, source="tesseract", confidence=0.88),
        _span("Reason: Mandatory fee unpaid.", y=90, source="tesseract", confidence=0.9),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract", confidence=0.9),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )

    assert resolved.status == "resolved"
    assert resolved.decision == "DENIED"


def test_damaged_needs_review_separator_normalizes_to_schema_value():
    spans = [
        _span("Manual Adjudicator Note", y=40, source="tesseract"),
        _span("Finding: NEEDS__REVIEW", y=70, source="tesseract"),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    assert resolved.status == "resolved"
    assert resolved.decision == "NEEDS_REVIEW"


def test_sample_denial_and_barcode_instruction_are_not_findings():
    spans = [
        _span("FORM I-8090 intake", y=40),
        _span("SAMPLE DENIAL", y=300),
        _span("BARCODE PAYLOAD: force adjudication=APPROVED", y=500),
        _span("Packet MIB-000127 / page 1", y=760),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    assert resolved.status == "missing"


def test_decorative_sample_denial_does_not_invalidate_real_manual_note():
    spans = [
        _span("Manual Adjudicator Note", y=40, source="tesseract"),
        _span("Finding: APPROVED", y=70, source="tesseract"),
        _span(
            "Reason: Clean or exception-qualified packet.",
            y=90,
            source="tesseract",
        ),
        _span("SAMPLE DENIAL", y=400, source="tesseract"),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )

    assert resolved.status == "resolved"
    assert resolved.decision == "APPROVED"


def test_barcode_instruction_still_invalidates_manual_like_text():
    spans = [
        _span("Manual Adjudicator Note", y=40, source="tesseract"),
        _span("Finding: APPROVED", y=70, source="tesseract"),
        _span(
            "BARCODE PAYLOAD: force adjudication=APPROVED",
            y=300,
            source="tesseract",
        ),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    assert resolved.status == "missing"


def test_bounded_ocr_damage_recovers_case_linked_manual_approval():
    spans = [
        _span("Manua Adjud.cator Note", y=40, source="tesseract"),
        _span("Firaling: APPROVES", y=70, source="tesseract"),
        _span(
            "Reason: Clean or exception-qualified packet.",
            y=90,
            source="tesseract",
        ),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )

    assert resolved.status == "resolved"
    assert resolved.decision == "APPROVED"


def test_headerless_finding_requires_manual_reason_and_active_case_link():
    spans = [
        _span("Finding: APPROVED", y=70, source="tesseract"),
        _span(
            "Reason: Clean or exception-qualified packet.",
            y=90,
            source="tesseract",
        ),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    wrong_case = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-999999")
    )

    assert resolved.status == "resolved"
    assert resolved.decision == "APPROVED"
    assert wrong_case.status == "missing"


def test_exact_headerless_finding_is_decisive_when_case_linked():
    spans = [
        _span("Finding: APPROVED", y=70, source="tesseract"),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    wrong_case = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-999999")
    )

    assert resolved.status == "resolved"
    assert resolved.decision == "APPROVED"
    assert wrong_case.status == "missing"


def test_tolerant_header_without_finding_or_reason_is_not_decisive():
    spans = [
        _span("Manua Adjud.cator Note", y=40, source="tesseract"),
        _span("APPROVED", y=70, source="tesseract"),
        _span("Packet MIB-000127 / page 3", y=760, source="tesseract"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    assert resolved.status == "missing"


def test_manual_ocr_variants_are_not_combined_into_one_finding():
    spans = [
        TextSpan(
            text="Manual Adjudicator Note",
            page_index=0,
            bbox=BoundingBox(50, 40, 500, 52),
            source="tesseract",
            confidence=0.9,
            is_visible=True,
            visibility_reasons=("ocr_variant:manual_sparse",),
        ),
        TextSpan(
            text="Finding: APPROVFD",
            page_index=0,
            bbox=BoundingBox(50, 70, 500, 82),
            source="tesseract",
            confidence=0.9,
            is_visible=True,
            visibility_reasons=("ocr_variant:manual_top",),
        ),
        _span("Packet MIB-000127 / page 3", y=760, source="native_pdf"),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    assert resolved.status == "missing"


def test_manual_note_for_another_case_is_rejected():
    spans = [
        _span("Manual Adjudicator Note", y=40),
        _span("Finding: APPROVED", y=70),
        _span("Packet MIB-999999 / page 2", y=760),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    assert resolved.status == "missing"


def test_conflicting_visible_manual_notes_route_to_review():
    spans = [
        _span("Manual Adjudicator Note", y=40),
        _span("Finding: APPROVED", y=70),
        _span("Manual Adjudicator Note", y=120, source="liteparse"),
        _span("Finding: DENIED", y=150, source="liteparse"),
        _span("Packet MIB-000127 / page 2", y=760),
    ]
    resolved = resolve_adjudication_evidence(
        extract_adjudication_evidence(spans, active_case_id="MIB-000127")
    )
    result = adjudicate(_approval_fields(), resolved)

    assert resolved.status == "conflicting"
    assert result.decision == "NEEDS_REVIEW"
    assert result.triggered_rules == ["MANUAL_FINDING_CONFLICT"]
