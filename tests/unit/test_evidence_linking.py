from dataclasses import replace

from mib_pipeline.evidence.link import link_candidates_to_active_case
from mib_pipeline.evidence.resolve import resolve_field
from mib_pipeline.extraction.baseline import extract_field_candidates
from mib_pipeline.types import BoundingBox, EvidenceCandidate, TextSpan


def _candidate(
    field: str,
    value: str,
    *,
    page: int,
    y: float,
    trust: int = 80,
) -> EvidenceCandidate:
    return EvidenceCandidate(
        field=field,
        raw_value=value,
        normalized_value=value,
        case_id=None,
        applicant_id=None,
        page_index=page,
        bbox=BoundingBox(70, y, 180, y + 12),
        document_type="intake_form",
        source_type="native_pdf",
        trust_tier=trust,
        extraction_method="test",
        extraction_confidence=0.95,
        visible=True,
        supporting_text=value,
    )


def test_mixed_case_page_excludes_locally_attached_adjacent_applicant():
    candidates = [
        _candidate("case_id", "MIB-000123", page=0, y=35),
        _candidate("applicant_name", "Active Person", page=0, y=200),
        _candidate("applicant_name", "Adjacent Person", page=0, y=550),
        _candidate("case_id", "MIB-000000", page=0, y=566),
    ]

    linked = link_candidates_to_active_case(candidates, "MIB-000123")
    names = [candidate for candidate in linked if candidate.field == "applicant_name"]

    assert [candidate.normalized_value for candidate in names] == ["Active Person"]
    assert names[0].case_id == "MIB-000123"
    assert names[0].applicant_id == "Active Person"


def test_manual_applicant_evidence_outranks_uncorrected_intake():
    corrected = _candidate("applicant_name", "Correct Person", page=0, y=100, trust=110)
    intake = _candidate("applicant_name", "Old Person", page=0, y=200, trust=95)

    resolved = resolve_field("applicant_name", [corrected, intake])

    assert resolved.status == "resolved"
    assert resolved.value == "Correct Person"


def test_exact_native_sponsor_correction_outranks_uncorrected_intake():
    spans = [
        TextSpan(
            text="MIB-000123 Intake Form Sponsor ID: SPN-1111",
            page_index=0,
            bbox=BoundingBox(70, 35, 420, 47),
            source="native_pdf",
            confidence=0.99,
            is_visible=True,
        ),
        TextSpan(
            text="Manual correction: sponsor is SPN-7331.",
            page_index=0,
            bbox=BoundingBox(70, 100, 350, 112),
            source="native_pdf",
            confidence=0.99,
            is_visible=True,
        ),
    ]

    candidates = extract_field_candidates(spans)
    linked = link_candidates_to_active_case(candidates, "MIB-000123")
    sponsor_candidates = [
        candidate for candidate in linked if candidate.field == "sponsor_id"
    ]
    resolved = resolve_field("sponsor_id", sponsor_candidates)

    assert resolved.status == "resolved"
    assert resolved.value == "SPN-7331"
    assert resolved.chosen is not None
    assert resolved.chosen.extraction_method == "manual_sponsor_correction"
    assert sum(
        candidate.normalized_value == "SPN-7331"
        for candidate in sponsor_candidates
    ) == 1


def test_sponsor_correction_requires_native_text():
    spans = [
        TextSpan(
            text="MIB-000123 Intake Form",
            page_index=0,
            bbox=BoundingBox(70, 35, 250, 47),
            source="native_pdf",
            confidence=0.99,
            is_visible=True,
        ),
        TextSpan(
            text="Manual correction: sponsor is SPN-7331.",
            page_index=0,
            bbox=BoundingBox(
                70,
                100,
                350,
                112,
                coordinate_space="render_pixels",
            ),
            source="tesseract",
            confidence=0.99,
            is_visible=True,
        ),
    ]

    candidates = extract_field_candidates(spans)

    assert not any(
        candidate.extraction_method == "manual_sponsor_correction"
        for candidate in candidates
    )
    assert any(
        candidate.field == "sponsor_id"
        and candidate.normalized_value == "SPN-7331"
        and candidate.extraction_method == "regex_sponsor_id"
        for candidate in candidates
    )


def test_sponsor_correction_requires_unambiguous_active_case_page():
    correction = _candidate("sponsor_id", "SPN-7331", page=0, y=100, trust=110)
    correction = replace(
        correction,
        extraction_method="manual_sponsor_correction",
    )
    candidates = [
        _candidate("case_id", "MIB-000123", page=0, y=35),
        _candidate("case_id", "MIB-000999", page=0, y=135),
        correction,
    ]

    linked = link_candidates_to_active_case(candidates, "MIB-000123")

    assert correction not in linked


def test_generic_linker_does_not_discard_receipt_specific_case_provenance():
    candidates = [
        _candidate("case_id", "MIB-000123", page=0, y=35),
        _candidate("fee_status", "paid", page=0, y=550),
        _candidate("case_id", "MIB-000000", page=0, y=566),
    ]

    linked = link_candidates_to_active_case(candidates, "MIB-000123")

    assert any(
        candidate.field == "fee_status" and candidate.normalized_value == "paid"
        for candidate in linked
    )
