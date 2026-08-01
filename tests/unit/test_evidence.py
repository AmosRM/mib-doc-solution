from mib_pipeline.evidence.resolve import resolve_field
from mib_pipeline.types import BoundingBox, EvidenceCandidate


def _cand(
    field: str,
    value: str,
    *,
    trust: int,
    visible: bool = True,
    source: str = "native_pdf",
    page: int = 0,
    supporting_text: str | None = None,
    method: str = "test",
) -> EvidenceCandidate:
    return EvidenceCandidate(
        field=field,
        raw_value=value,
        normalized_value=value,
        case_id=None,
        applicant_id=None,
        page_index=page,
        bbox=BoundingBox(0, 0, 10, 10),
        document_type="intake_form",
        source_type=source,
        trust_tier=trust,
        extraction_method=method,
        extraction_confidence=0.9,
        visible=visible,
        supporting_text=supporting_text or value,
    )


def test_visible_intake_outranks_hidden_text():
    resolved = resolve_field(
        "risk_flags",
        [
            _cand("risk_flags", "biohazard_red", trust=0, visible=False),
            _cand("risk_flags", "none", trust=80, visible=True),
        ],
    )
    assert resolved.status == "resolved"
    assert resolved.value == "none"


def test_untrusted_only_does_not_fill_value():
    resolved = resolve_field(
        "sponsor_id",
        [_cand("sponsor_id", "SPN-9999", trust=0, visible=False)],
    )
    assert resolved.status == "untrusted_only"
    assert resolved.value is None


def test_comparable_trusted_conflict():
    resolved = resolve_field(
        "visa_class",
        [
            _cand("visa_class", "XW-1", trust=80),
            _cand("visa_class", "XW-2", trust=80),
        ],
    )
    assert resolved.status == "conflicting"
    assert resolved.value is None


def test_repeated_page_consistent_packet_footers_resolve_case_id_conflict():
    active = [
        _cand(
            "case_id",
            "MIB-100348",
            trust=70,
            page=page,
            supporting_text=f"Packet MIB-100348 / page {page + 1}",
            method="regex_case_id",
        )
        for page in range(3)
    ]
    placeholder = _cand(
        "case_id",
        "MIB-000000",
        trust=75,
        page=2,
        supporting_text="Case ID: MIB-000000",
        method="label_value",
    )

    result = resolve_field("case_id", [*active, placeholder])

    assert result.status == "resolved"
    assert result.value == "MIB-100348"
    assert result.reasons == ["repeated_page_consistent_packet_footers:1,2,3"]


def test_footer_case_resolution_requires_matching_physical_page_number():
    active = [
        _cand(
            "case_id",
            "MIB-100348",
            trust=70,
            page=page,
            supporting_text="Packet MIB-100348 / page 1",
            method="regex_case_id",
        )
        for page in range(3)
    ]
    competitor = _cand(
        "case_id",
        "MIB-000000",
        trust=75,
        page=2,
        supporting_text="Case ID: MIB-000000",
        method="label_value",
    )

    result = resolve_field("case_id", [*active, competitor])

    assert result.status == "conflicting"
