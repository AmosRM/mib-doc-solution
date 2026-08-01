from io import BytesIO

from PIL import Image, ImageDraw

from mib_pipeline.adjudication.engine import adjudicate
from mib_pipeline.evidence.resolve import resolve_fields
from mib_pipeline.extraction.baseline import extract_field_candidates
from mib_pipeline.extraction.fee import (
    _bbox_has_horizontal_strike,
    extract_agreed_fee_candidate,
    extract_fee_receipt_candidates,
)
from mib_pipeline.types import BoundingBox, EvidenceCandidate, ResolvedField, TextSpan


def _span(
    text: str,
    x0: float,
    y0: float,
    *,
    source: str = "native_pdf",
    confidence: float = 1.0,
) -> TextSpan:
    coordinate_space = "render_pixels" if source == "tesseract" else "pdf_points"
    return TextSpan(
        text=text,
        page_index=0,
        bbox=BoundingBox(x0, y0, x0 + max(20, len(text) * 6), y0 + 10, coordinate_space),
        source=source,
        confidence=confidence,
        is_visible=True,
    )


def _receipt(
    status: str,
    amount: str | None,
    waiver: str | None,
    *,
    source: str = "native_pdf",
) -> list[TextSpan]:
    spans = [
        _span("MIB", 10, 10, source=source),
        _span("Fee", 40, 10, source=source),
        _span("Receipt", 70, 10, source=source),
        _span("Case", 10, 30, source=source),
        _span("ID:", 45, 30, source=source),
        _span("MIB-123456", 70, 30, source=source),
        _span("Fee", 10, 50, source=source),
        _span("Status:", 40, 50, source=source),
        _span(status, 90, 50, source=source, confidence=0.85),
    ]
    if amount is not None:
        spans.extend(
            [
                _span("Amount", 10, 70, source=source),
                _span(amount, 90, 70, source=source),
            ]
        )
    if waiver is not None:
        spans.extend(
            [
                _span("Waiver", 10, 90, source=source),
                _span("Code", 50, 90, source=source),
                _span(waiver, 90, 90, source=source),
            ]
        )
    return spans


def _resolved(value: str, chosen: EvidenceCandidate | None = None) -> ResolvedField:
    return ResolvedField(
        field="fee_status",
        value=value,
        chosen=chosen,
        status="resolved",
        confidence=0.9,
    )


def test_positive_amount_overrides_struck_unpaid_status() -> None:
    candidates = extract_fee_receipt_candidates(_receipt("unpaid", "$809.00", "N/A"))
    assert len(candidates) == 1
    assert candidates[0].normalized_value == "paid"
    assert candidates[0].extraction_method == "fee_receipt_effective"


def test_diplomatic_waiver_determines_effective_status() -> None:
    candidates = extract_fee_receipt_candidates(
        _receipt("paid", "$0.00", "DIP-WAIVER")
    )
    assert candidates[0].normalized_value == "waived"


def test_word_level_ocr_recovers_common_waived_damage() -> None:
    candidates = extract_fee_receipt_candidates(
        _receipt("walved", None, None, source="tesseract")
    )
    assert candidates[0].normalized_value == "waived"
    assert candidates[0].document_type == "fee_receipt"


def _blank_receipt_png() -> bytes:
    image = Image.new("L", (1200, 900), 255)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_dual_preprocess_fee_requires_active_case_and_family_agreement() -> None:
    grayscale = _receipt("paid", None, None, source="tesseract")
    threshold = _receipt("paid", None, None, source="tesseract")

    candidate = extract_agreed_fee_candidate(
        [
            ("grayscale", "gray", grayscale),
            ("threshold", "threshold", threshold),
        ],
        png_bytes=_blank_receipt_png(),
        active_case_id="MIB-123456",
        page_case_ids={"MIB-123456"},
    )

    assert candidate is not None
    assert candidate.normalized_value == "paid"
    assert candidate.extraction_method == "fee_status_dual_preprocess"

    assert (
        extract_agreed_fee_candidate(
            [
                ("grayscale", "gray", grayscale),
                ("threshold", "threshold", threshold),
            ],
            png_bytes=_blank_receipt_png(),
            active_case_id="MIB-123456",
            page_case_ids={"MIB-123456", "MIB-999999"},
        )
        is None
    )


def test_dual_preprocess_fee_uses_exact_page_link_when_variant_ids_are_damaged() -> None:
    grayscale = _receipt("waived", None, None, source="tesseract")
    threshold = _receipt("waived", None, None, source="tesseract")
    for spans, damaged in (
        (grayscale, "MIB-12345S"),
        (threshold, "MIB-O23456"),
    ):
        spans[5] = _span(damaged, 70, 30, source="tesseract")

    candidate = extract_agreed_fee_candidate(
        [
            ("grayscale", "gray", grayscale),
            ("threshold", "threshold", threshold),
        ],
        png_bytes=_blank_receipt_png(),
        active_case_id="MIB-123456",
        page_case_ids={"MIB-123456"},
    )

    assert candidate is not None
    assert candidate.normalized_value == "waived"
    assert candidate.case_id == "MIB-123456"


def test_dual_preprocess_fee_rejects_conflict_and_visible_strike() -> None:
    paid = _receipt("paid", None, None, source="tesseract")
    unpaid = _receipt("unpaid", None, None, source="tesseract")
    assert (
        extract_agreed_fee_candidate(
            [
                ("grayscale", "gray", paid),
                ("threshold", "threshold", unpaid),
            ],
            png_bytes=_blank_receipt_png(),
            active_case_id="MIB-123456",
            page_case_ids={"MIB-123456"},
        )
        is None
    )

    status_bbox = paid[-1].bbox
    image = Image.new("L", (1200, 900), 255)
    draw = ImageDraw.Draw(image)
    y = round((status_bbox.y0 + status_bbox.y1) / 2)
    draw.line((status_bbox.x0, y, status_bbox.x1, y), fill=0, width=2)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    assert _bbox_has_horizontal_strike(buffer.getvalue(), status_bbox)
    assert (
        extract_agreed_fee_candidate(
            [
                ("grayscale", "gray", paid),
                ("threshold", "threshold", paid),
            ],
            png_bytes=buffer.getvalue(),
            active_case_id="MIB-123456",
            page_case_ids={"MIB-123456"},
        )
        is None
    )


def test_dual_preprocess_fee_rejects_nonreceipt_and_amount_contradiction() -> None:
    nonreceipt = [
        _span("Case ID: MIB-123456", 10, 30, source="tesseract"),
        _span("Fee Status: paid", 10, 50, source="tesseract"),
    ]
    contradictory = _receipt("unpaid", "$809.00", None, source="tesseract")

    for spans in (nonreceipt, contradictory):
        assert (
            extract_agreed_fee_candidate(
                [
                    ("grayscale", "gray", spans),
                    ("threshold", "threshold", spans),
                ],
                png_bytes=_blank_receipt_png(),
                active_case_id="MIB-123456",
                page_case_ids={"MIB-123456"},
            )
            is None
        )


def test_damaged_ocr_status_label_and_value_remain_constrained_to_receipt() -> None:
    spans = _receipt("unpatd", None, None, source="tesseract")
    for index, span in enumerate(spans):
        if span.text == "Status:":
            spans[index] = _span(
                "Stetua:",
                span.bbox.x0,
                span.bbox.y0,
                source="tesseract",
            )
    candidates = extract_fee_receipt_candidates(spans)
    assert candidates[0].normalized_value == "unpaid"
    assert candidates[0].case_id == "MIB-123456"


def test_zero_dollar_unpaid_receipt_remains_unpaid() -> None:
    candidates = extract_fee_receipt_candidates(_receipt("unpaid", "$0.00", "N/A"))
    assert candidates[0].normalized_value == "unpaid"


def test_text_outside_fee_receipt_context_is_ignored() -> None:
    spans = [_span("Fee Status: unpaid", 10, 10)]
    assert extract_fee_receipt_candidates(spans) == []


def test_unpaid_denial_requires_case_matched_fee_receipt() -> None:
    candidate = extract_fee_receipt_candidates(_receipt("unpaid", "$0.00", "N/A"))[0]
    fields = {
        "case_id": ResolvedField(
            field="case_id",
            value="MIB-123456",
            chosen=None,
            status="resolved",
            confidence=0.9,
        ),
        "fee_status": _resolved("unpaid", candidate),
    }
    assert adjudicate(fields).decision == "DENIED"

    mismatched = EvidenceCandidate(
        **{**candidate.__dict__, "case_id": "MIB-999999"}
    )
    fields["fee_status"] = _resolved("unpaid", mismatched)
    result = adjudicate(fields)
    assert result.decision == "NEEDS_REVIEW"
    assert "fee_unpaid_provenance_unverified" in result.blocking_unknowns


def test_unpaid_denial_accepts_case_matched_receipt_as_same_value_support() -> None:
    receipt = extract_fee_receipt_candidates(_receipt("unpaid", None, None))[0]
    note_candidate = EvidenceCandidate(
        field="fee_status",
        raw_value="unpaid",
        normalized_value="unpaid",
        case_id=None,
        applicant_id=None,
        page_index=1,
        bbox=None,
        document_type="adjudicator",
        source_type="tesseract",
        trust_tier=90,
        extraction_method="spatial_right",
        extraction_confidence=0.9,
        visible=True,
        supporting_text="Mandatory fee -> unpaid",
    )
    fields = {
        "case_id": ResolvedField(
            field="case_id",
            value="MIB-123456",
            chosen=None,
            status="resolved",
            confidence=0.9,
        ),
        "fee_status": ResolvedField(
            field="fee_status",
            value="unpaid",
            chosen=note_candidate,
            alternatives=[receipt],
            status="resolved",
            confidence=0.9,
        ),
    }
    assert adjudicate(fields).decision == "DENIED"


def test_dedicated_receipt_candidate_outranks_raw_spatial_status() -> None:
    spans = _receipt("unpaid", "$809.00", "N/A")
    effective = extract_fee_receipt_candidates(spans)[0]
    raw = EvidenceCandidate(
        field="fee_status",
        raw_value="unpaid",
        normalized_value="unpaid",
        case_id=None,
        applicant_id=None,
        page_index=0,
        bbox=spans[-1].bbox,
        document_type="unclassified",
        source_type="native_pdf",
        trust_tier=35,
        extraction_method="spatial_right",
        extraction_confidence=0.99,
        visible=True,
        supporting_text="Fee Status -> unpaid",
    )
    resolved = resolve_fields([raw, effective])["fee_status"]
    assert resolved.status == "resolved"
    assert resolved.value == "paid"


def test_full_extraction_discards_superseded_raw_receipt_status() -> None:
    spans = _receipt("paid", "$0.00", "DIP-WAIVER")
    # A misleading page-level hint must not make the raw status compete with
    # the effective receipt interpretation.
    spans.append(_span("Observed flags: illegible_biometrics", 10, 120))
    candidates = [
        candidate
        for candidate in extract_field_candidates(spans)
        if candidate.field == "fee_status"
    ]
    assert [(candidate.normalized_value, candidate.extraction_method) for candidate in candidates] == [
        ("waived", "fee_receipt_effective")
    ]
    assert resolve_fields(candidates)["fee_status"].value == "waived"


def test_fuzzy_image_receipt_requires_repeated_case_link() -> None:
    spans = [
        _span("IB", 10, 10, source="tesseract"),
        _span("Fee", 35, 10, source="tesseract"),
        _span("Receipt", 65, 10, source="tesseract"),
        _span("Case ID: MIB-123456", 10, 30, source="tesseract"),
        _span("ee Status: paid", 10, 50, source="tesseract"),
        _span("Packet MIB-123456 / page 2", 10, 700, source="tesseract"),
    ]
    candidates = extract_fee_receipt_candidates(spans)
    assert len(candidates) == 1
    assert candidates[0].normalized_value == "paid"
    assert candidates[0].case_id == "MIB-123456"

    spans[-1] = _span(
        "Packet MIB-654321 / page 2",
        10,
        700,
        source="tesseract",
    )
    assert extract_fee_receipt_candidates(spans) == []


def test_fuzzy_status_only_waiver_is_not_inferred() -> None:
    spans = [
        _span("IB Fee Receipt", 10, 10, source="tesseract"),
        _span("Case ID: MIB-123456", 10, 30, source="tesseract"),
        _span("ee Status: waived", 10, 50, source="tesseract"),
        _span("Packet MIB-123456 / page 2", 10, 700, source="tesseract"),
    ]
    assert extract_fee_receipt_candidates(spans) == []


def test_sample_denial_marker_suppresses_fuzzy_receipt() -> None:
    spans = [
        _span("IB Fee Receipt", 10, 10, source="tesseract"),
        _span("Case ID: MIB-123456", 10, 30, source="tesseract"),
        _span("ee Status: unpaid", 10, 50, source="tesseract"),
        _span("Packet MIB-123456 / page 2", 10, 700, source="tesseract"),
    ]
    spans.append(_span("SAMPLE DENIAL", 100, 300, source="tesseract"))
    assert extract_fee_receipt_candidates(spans) == []


def test_sample_denial_marker_suppresses_degraded_status_with_exact_header() -> None:
    spans = [
        _span("MIB Fee Receipt", 10, 10, source="tesseract"),
        _span("Case ID: MIB-123456", 10, 30, source="tesseract"),
        _span("ee Status: paid", 10, 50, source="tesseract"),
        _span("Packet MIB-123456 / page 2", 10, 700, source="tesseract"),
        _span("SAMPLE DENIAL", 100, 300, source="tesseract"),
    ]
    assert extract_fee_receipt_candidates(spans) == []
