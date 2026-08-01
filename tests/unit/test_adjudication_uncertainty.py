from datetime import date

from mib_pipeline.adjudication.uncertainty import (
    PacketReceiptEvidence,
    critical_unreadable_fields,
    extract_packet_receipt_date,
    potentially_stale_arrival,
    stale_arrival_denial_supported,
    unresolved_sponsor_letter_pages,
)
from mib_pipeline.types import (
    BoundingBox,
    EvidenceCandidate,
    PageManifest,
    ResolvedField,
    TextSpan,
)


def _page() -> PageManifest:
    return PageManifest(
        page_index=0,
        width=612,
        height=792,
        rotation=0,
        crop_box=BoundingBox(0, 0, 612, 792),
        native_span_count=2,
        visible_native_char_count=61,
        image_count=1,
        likely_scanned=True,
    )


def _ocr_words(text: str, *, confidence: float) -> list[TextSpan]:
    return [
        TextSpan(
            word,
            0,
            BoundingBox(index * 25, 50, index * 25 + 20, 62, "render_pixels"),
            "tesseract",
            confidence,
            True,
        )
        for index, word in enumerate(text.split())
    ]


def _fields(visa: str = "MED-3") -> dict[str, ResolvedField]:
    return {
        "visa_class": ResolvedField(
            field="visa_class",
            value=visa,
            chosen=None,
            status="resolved",
            confidence=0.9,
        )
    }


def _with_arrival(visa: str, arrival: str) -> dict[str, ResolvedField]:
    fields = _fields(visa)
    fields["arrival_date"] = ResolvedField(
        field="arrival_date",
        value=arrival,
        chosen=None,
        status="resolved",
        confidence=0.9,
    )
    return fields


def _candidate(
    field: str,
    value: str,
    *,
    source: str = "native_pdf",
    trust: int = 80,
) -> EvidenceCandidate:
    return EvidenceCandidate(
        field=field,
        raw_value=value,
        normalized_value=value,
        case_id=None,
        applicant_id=None,
        page_index=0,
        bbox=BoundingBox(10, 10, 100, 20),
        document_type="intake_form",
        source_type=source,
        trust_tier=trust,
        extraction_method="test",
        extraction_confidence=0.9,
        visible=True,
        supporting_text=value,
    )


def test_low_confidence_unlinked_sponsor_letter_blocks_residual_approval():
    ocr = _ocr_words(
        "Scrrar Alssiafis Lefer Sanz Da Agpicm Golde Dead Rae meh Visti EG "
        "Packet MIB-000470 page 1 Synthetic document",
        confidence=0.47,
    )
    assert unresolved_sponsor_letter_pages([_page()], [], ocr, _fields()) == [0]


def test_clean_or_linked_sponsor_letter_does_not_create_uncertainty():
    clean = _ocr_words(
        "Sponsor Attestation Letter Sponsor ID SPN-1502 Applicant Zamora Mirakesh "
        "Purpose medical consult Visa Class XW-2 Packet MIB-000946",
        confidence=0.87,
    )
    assert unresolved_sponsor_letter_pages([_page()], [], clean, _fields()) == []


def test_diplomatic_packet_does_not_require_sponsor_letter_resolution():
    damaged = _ocr_words(
        "Scrrar Alssiafis Lefer Sanz Da Agpicm Golde Dead Rae meh Visti EG "
        "Packet MIB-000470 page 1 Synthetic document",
        confidence=0.47,
    )
    assert unresolved_sponsor_letter_pages([_page()], [], damaged, _fields("DIP-1")) == []


def test_unrelated_damaged_page_does_not_trigger_sponsor_guard():
    ocr = _ocr_words(
        "Planetary Registry Extract Home World unreadable archive copy filed",
        confidence=0.4,
    )
    assert unresolved_sponsor_letter_pages([_page()], [], ocr, _fields()) == []


def test_later_gibberish_window_does_not_make_registry_page_a_sponsor_letter():
    ocr = _ocr_words(
        "Planetary Registry Extract aqk eam Heme Wierik Pompe Ope tae Le fs "
        "Do SED fom new aa Gee Packet MIB-000301",
        confidence=0.49,
    )
    assert unresolved_sponsor_letter_pages([_page()], [], ocr, _fields()) == []


def test_explicit_unreadable_arrival_is_retained_as_blocking_evidence():
    spans = [
        TextSpan(
            "Arrival Date",
            0,
            BoundingBox(70, 200, 140, 212),
            "native_pdf",
            1.0,
            True,
        ),
        TextSpan(
            "UNREADABLE",
            0,
            BoundingBox(200, 200, 280, 212),
            "native_pdf",
            1.0,
            True,
        ),
    ]
    assert critical_unreadable_fields(spans) == ["arrival_date"]


def test_old_non_diplomatic_arrival_is_potentially_stale():
    assert potentially_stale_arrival(_with_arrival("MED-3", "2025-09-08")) is True
    assert potentially_stale_arrival(_with_arrival("XW-1", "2026-02-04")) is False
    assert potentially_stale_arrival(_with_arrival("DIP-1", "2025-08-21")) is False


def test_packet_specific_receipt_date_replaces_snapshot_for_staleness():
    fields = _with_arrival("MED-3", "2025-08-21")
    recent_receipt = PacketReceiptEvidence(
        value=date(2025, 9, 1),
        page_index=0,
        source_type="native_pdf",
        supporting_text="Packet Receipt Date: 2025-09-01",
    )
    assert potentially_stale_arrival(fields) is True
    assert potentially_stale_arrival(fields, recent_receipt) is False


def test_exact_case_linked_packet_receipt_date_is_extracted():
    spans = [
        TextSpan(
            "Packet Receipt Date: 2026-02-01",
            0,
            BoundingBox(50, 50, 250, 65),
            "native_pdf",
            1.0,
            True,
        ),
        TextSpan(
            "Case ID: MIB-123456",
            0,
            BoundingBox(50, 75, 200, 90),
            "native_pdf",
            1.0,
            True,
        ),
    ]
    evidence = extract_packet_receipt_date(spans, active_case_id="MIB-123456")
    assert evidence is not None
    assert evidence.value.isoformat() == "2026-02-01"
    assert evidence.source_type == "native_pdf"


def test_fee_receipt_or_mixed_case_page_is_not_packet_receipt_evidence():
    fee_only = [
        TextSpan(
            "MIB Fee Receipt Case ID MIB-123456",
            0,
            BoundingBox(50, 50, 250, 65),
            "native_pdf",
            1.0,
            True,
        )
    ]
    assert extract_packet_receipt_date(
        fee_only,
        active_case_id="MIB-123456",
    ) is None

    mixed = [
        TextSpan(
            "Packet Receipt Date: 2026-02-01 MIB-123456 MIB-654321",
            0,
            BoundingBox(50, 50, 400, 65),
            "native_pdf",
            1.0,
            True,
        )
    ]
    assert extract_packet_receipt_date(mixed, active_case_id="MIB-123456") is None


def test_hard_stale_denial_requires_native_visa_and_arrival_provenance():
    fields = _with_arrival("MED-3", "2025-08-21")
    fields["visa_class"].chosen = _candidate("visa_class", "MED-3")
    fields["arrival_date"].chosen = _candidate(
        "arrival_date",
        "2025-08-21",
    )
    assert stale_arrival_denial_supported(fields) is True

    fields["visa_class"].chosen = _candidate(
        "visa_class",
        "MED-3",
        source="tesseract",
    )
    assert stale_arrival_denial_supported(fields) is False
