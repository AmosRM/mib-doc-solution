from mib_pipeline.extraction.repair import repair_emitted_fields, repair_text
from mib_pipeline.types import BoundingBox, TextSpan


def _span(
    text: str,
    x0: float,
    y0: float,
    *,
    page_index: int = 0,
    source: str = "native_pdf",
    is_visible: bool = True,
) -> TextSpan:
    coordinate_space = "render_pixels" if source == "tesseract" else "pdf_points"
    return TextSpan(
        text=text,
        page_index=page_index,
        bbox=BoundingBox(x0, y0, x0 + max(20, len(text) * 6), y0 + 10, coordinate_space),
        source=source,
        confidence=1.0,
        is_visible=is_visible,
    )


def _registry_page(name: str, **kwargs) -> list[TextSpan]:
    return [
        _span("Planetary Registry Extract", 10, 10, **kwargs),
        _span("Registry Name", 10, 30, **kwargs),
        _span(name, 120, 30, **kwargs),
    ]


BASE = {
    "applicant_name": "Wrong Name",
    "species_code": "ORION_GRAYS",
    "home_world": "Kepler-186f",
    "visa_class": "unknown",
    "sponsor_id": "SPN-1042",
    "arrival_date": "2026-04-17",
    "declared_purpose": "research",
    "risk_flags": "none",
    "fee_status": "paid",
}


def test_registry_row_overrides_resolved_applicant_name():
    repaired, applied = repair_emitted_fields(BASE, _registry_page("Veenax Oriix"))
    assert repaired["applicant_name"] == "Veenax Oriix"
    assert applied == ["applicant_name:registry_row"]


def test_conflicting_registry_rows_do_not_repair():
    spans = _registry_page("Veenax Oriix") + [
        _span("Registry Name", 10, 60),
        _span("Solnax Solzarn", 120, 60),
    ]
    repaired, applied = repair_emitted_fields(BASE, spans)
    assert repaired["applicant_name"] == "Wrong Name"
    assert applied == []


def test_hidden_registry_row_cannot_supply_a_name():
    spans = _registry_page("Veenax Oriix", is_visible=False)
    repaired, applied = repair_emitted_fields(BASE, spans)
    assert repaired["applicant_name"] == "Wrong Name"
    assert applied == []


def test_ocr_registry_row_cannot_supply_a_name():
    spans = _registry_page("Veenax Oriix", source="tesseract")
    repaired, applied = repair_emitted_fields(BASE, spans)
    assert repaired["applicant_name"] == "Wrong Name"
    assert applied == []


def test_sponsor_attestation_fills_unset_visa():
    spans = [
        _span("The sponsor acknowledges responsibility for class", 10, 10),
        _span("DIP-1 compliance and immediate notification.", 10, 30),
    ]
    repaired, applied = repair_emitted_fields(BASE, spans)
    assert repaired["visa_class"] == "DIP-1"
    assert applied == ["visa_class:sponsor_attestation"]


def test_sponsor_attestation_never_overrides_a_resolved_visa():
    values = {**BASE, "visa_class": "XW-2"}
    spans = [_span("responsibility for class DIP-1 compliance", 10, 10)]
    repaired, applied = repair_emitted_fields(values, spans)
    assert repaired["visa_class"] == "XW-2"
    assert applied == []


def test_sponsor_attestation_never_supplies_transit_7():
    spans = [_span("responsibility for class TRANSIT-7 compliance", 10, 10)]
    repaired, applied = repair_emitted_fields(BASE, spans)
    assert repaired["visa_class"] == "unknown"
    assert applied == []


def test_fallback_name_only_fills_an_unset_applicant():
    values = {**BASE, "applicant_name": "unknown"}
    spans = [_span("Applicant: Oridane Xannax", 10, 10)]
    repaired, applied = repair_emitted_fields(values, spans)
    assert repaired["applicant_name"] == "Oridane Xannax"
    assert applied == ["applicant_name:visible_fallback"]


def test_repair_leaves_untouched_fields_alone():
    repaired, _ = repair_emitted_fields(BASE, _registry_page("Veenax Oriix"))
    for name in ("species_code", "home_world", "sponsor_id", "risk_flags", "fee_status"):
        assert repaired[name] == BASE[name]


def test_repair_text_orders_spans_geometrically_not_by_list_order():
    spans = [
        _span("Veenax Oriix", 120, 30),
        _span("Registry Name", 10, 30),
    ]
    assert "Registry Name Veenax Oriix" in repair_text(spans)
