from mib_pipeline.ocr.tesseract import (
    _is_sample_denial_ocr,
    page_might_have_manual_note,
    page_needs_ocr,
)
from mib_pipeline.types import BoundingBox, PageManifest, TextSpan


def _page(*, chars: int, scanned: bool = False, images: int = 0) -> PageManifest:
    return PageManifest(
        page_index=0,
        width=612,
        height=792,
        rotation=0,
        crop_box=BoundingBox(0, 0, 612, 792),
        native_span_count=10,
        visible_native_char_count=chars,
        image_count=images,
        likely_scanned=scanned,
    )


def test_clean_native_page_skips_ocr():
    text = (
        "case id applicant species home world visa sponsor arrival purpose risk fee "
        "MIB intake form complete fields"
    )
    assert page_needs_ocr(_page(chars=200), text) is False


def test_sparse_or_scanned_page_triggers_ocr():
    assert page_needs_ocr(_page(chars=10, scanned=True, images=1), "Case ID") is True
    assert page_needs_ocr(_page(chars=20), "hello") is True


def test_sample_denial_ocr_tolerates_red_channel_damage():
    assert _is_sample_denial_ocr("SAMPLFQENIAL")
    assert _is_sample_denial_ocr("SAWIPLE")
    assert not _is_sample_denial_ocr("CASEWORK FILED")


def _ocr_span(text: str) -> TextSpan:
    return TextSpan(
        text=text,
        page_index=0,
        bbox=BoundingBox(0, 0, 100, 20, coordinate_space="render_pixels"),
        source="tesseract",
        confidence=0.9,
        is_visible=True,
    )


def test_manual_note_variant_router_accepts_damaged_finding_fragment():
    assert page_might_have_manual_note(
        [_ocr_span("Firaling:"), _ocr_span("APPROVES")]
    )


def test_manual_note_variant_router_accepts_damaged_approval_reason():
    assert page_might_have_manual_note(
        [_ocr_span("Clan"), _ocr_span("eecepon"), _ocr_span("ied packet")]
    )


def test_manual_note_variant_router_rejects_unrelated_form_text():
    assert not page_might_have_manual_note(
        [_ocr_span("FORM I-8090"), _ocr_span("Applicant"), _ocr_span("CASEWORK")]
    )
