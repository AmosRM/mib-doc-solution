from mib_pipeline.adjudication.engine import adjudicate
from mib_pipeline.types import BoundingBox, EvidenceCandidate, ResolvedField


def _resolved(
    field: str,
    value: str,
    *,
    source: str = "native_pdf",
    case_id: str = "MIB-100001",
    warning: str = "active_case_page_exact",
) -> ResolvedField:
    document_type = {
        "fee_status": "fee_receipt",
        "risk_flags": "biometric_slip",
    }.get(field, "intake_form")
    candidate = EvidenceCandidate(
        field=field,
        raw_value=value,
        normalized_value=value,
        case_id=case_id,
        applicant_id=None,
        page_index=0,
        bbox=BoundingBox(10, 10, 100, 20),
        document_type=document_type,
        source_type=source,
        trust_tier=80,
        extraction_method="test",
        extraction_confidence=0.9,
        visible=True,
        supporting_text=value,
        warnings=(warning,),
    )
    return ResolvedField(
        field=field,
        value=value,
        chosen=candidate,
        status="resolved",
        confidence=0.9,
    )


def _missing(field: str) -> ResolvedField:
    return ResolvedField(field=field, value=None, chosen=None, status="missing", confidence=0.0)


def _base_fields(**overrides: ResolvedField) -> dict[str, ResolvedField]:
    fields = {
        "case_id": _resolved("case_id", "MIB-100001"),
        "applicant_name": _resolved("applicant_name", "Zed Zarnax"),
        "species_code": _resolved("species_code", "ORION_GRAYS"),
        "home_world": _resolved("home_world", "Kepler-186f"),
        "visa_class": _resolved("visa_class", "XW-2"),
        "sponsor_id": _resolved("sponsor_id", "SPN-1042"),
        "arrival_date": _resolved("arrival_date", "2026-04-17"),
        "declared_purpose": _resolved("declared_purpose", "research"),
        "risk_flags": _resolved("risk_flags", "none"),
        "fee_status": _resolved("fee_status", "paid"),
    }
    fields.update(overrides)
    return fields


def test_hard_denial_for_active_warrant():
    result = adjudicate(_base_fields(risk_flags=_resolved("risk_flags", "active_warrant")))
    assert result.decision == "DENIED"
    assert any(rule.startswith("RISK_HARD_DENIAL") for rule in result.triggered_rules)


def test_revoked_sponsor_denial():
    result = adjudicate(_base_fields(sponsor_id=_resolved("sponsor_id", "SPN-0007")))
    assert result.decision == "DENIED"


def test_revoked_sponsor_requires_exact_active_case_provenance():
    ambiguous = adjudicate(
        _base_fields(
            sponsor_id=_resolved(
                "sponsor_id",
                "SPN-0007",
                warning="ambiguous_case_page",
            )
        )
    )
    cross_case = adjudicate(
        _base_fields(
            sponsor_id=_resolved(
                "sponsor_id",
                "SPN-0007",
                case_id="MIB-999999",
            )
        )
    )

    assert ambiguous.decision == "NEEDS_REVIEW"
    assert cross_case.decision == "NEEDS_REVIEW"
    assert "revoked_sponsor_provenance_unverified" in ambiguous.blocking_unknowns


def test_unresolved_visa_and_trusted_waiver_preserve_possible_dip_exception():
    result = adjudicate(
        _base_fields(
            visa_class=_missing("visa_class"),
            sponsor_id=_resolved("sponsor_id", "SPN-0139", source="tesseract"),
            fee_status=_resolved("fee_status", "waived", source="tesseract"),
        )
    )

    assert result.decision == "NEEDS_REVIEW"
    assert "possible_diplomatic_exception:waived_fee" in result.blocking_unknowns


def test_transit_denied():
    result = adjudicate(_base_fields(visa_class=_resolved("visa_class", "TRANSIT-7")))
    assert result.decision == "DENIED"


def test_ocr_only_transit_cannot_override_rescinded_denial():
    result = adjudicate(
        _base_fields(
            visa_class=_resolved(
                "visa_class",
                "TRANSIT-7",
                source="tesseract",
            ),
            risk_flags=_resolved("risk_flags", "rescinded_denial"),
        )
    )

    assert result.decision == "NEEDS_REVIEW"
    assert result.triggered_rules == ["REVIEW_FLAGS:rescinded_denial"]
    assert "transit_only_ocr_conflicts_with_rescission" in result.blocking_unknowns


def test_exact_native_transit_and_uncontested_ocr_transit_remain_denials():
    native = adjudicate(
        _base_fields(
            visa_class=_resolved("visa_class", "TRANSIT-7"),
            risk_flags=_resolved("risk_flags", "rescinded_denial"),
        )
    )
    ocr = adjudicate(
        _base_fields(
            visa_class=_resolved(
                "visa_class",
                "TRANSIT-7",
                source="tesseract",
            )
        )
    )

    assert native.decision == "DENIED"
    assert ocr.decision == "DENIED"


def test_review_flag_routes_to_review():
    result = adjudicate(_base_fields(risk_flags=_resolved("risk_flags", "identity_conflict")))
    assert result.decision == "NEEDS_REVIEW"


def test_missing_critical_evidence_is_review_not_approve():
    result = adjudicate(
        _base_fields(
            risk_flags=_missing("risk_flags"),
            fee_status=_missing("fee_status"),
        )
    )
    assert result.decision == "NEEDS_REVIEW"


def test_clear_packet_can_approve():
    result = adjudicate(_base_fields())
    assert result.decision == "APPROVED"


def test_never_defaults_to_approved_on_empty():
    empty = {name: _missing(name) for name in [
        "case_id",
        "applicant_name",
        "species_code",
        "home_world",
        "visa_class",
        "sponsor_id",
        "arrival_date",
        "declared_purpose",
        "risk_flags",
        "fee_status",
    ]}
    result = adjudicate(empty)
    assert result.decision == "NEEDS_REVIEW"
