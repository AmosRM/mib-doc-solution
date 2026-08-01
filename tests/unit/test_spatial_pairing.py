from __future__ import annotations

from pathlib import Path

import fitz

from mib_pipeline.evidence.resolve import resolve_fields
from mib_pipeline.extraction.baseline import extract_field_candidates
from mib_pipeline.extraction.spatial import (
    _combine_multiline_labels,
    _normalize_applicant_name,
    detect_labels,
    extract_spatial_candidates,
)
from mib_pipeline.pdf.pymupdf_adapter import extract_with_pymupdf
from mib_pipeline.types import BoundingBox, TextSpan
from tests.fixtures.make_spatial_fixtures import (
    write_multiline_label,
    write_neighboring_labels_only,
    write_ocr_duplicate_native_preferred,
    write_same_line_right,
    write_two_column_swap_trap,
    write_value_below_label,
)


def _resolved(pdf: Path) -> dict[str, str | None]:
    spans, _pages = extract_with_pymupdf(pdf)
    fields = resolve_fields(extract_field_candidates(spans))
    return {name: fields[name].value for name in fields}


def test_same_line_right_extracts_fee_arrival_and_identity(tmp_path: Path):
    pdf = tmp_path / "same_line_right.pdf"
    write_same_line_right(pdf)
    values = _resolved(pdf)
    assert values["case_id"] == "MIB-200001"
    assert values["fee_status"] == "paid"
    assert values["arrival_date"] == "2026-04-17"
    assert values["applicant_name"] == "Zed Zarnax"
    assert values["species_code"] == "ORION_GRAYS"
    assert values["home_world"] == "Kepler-186f"
    assert values["declared_purpose"] == "research"
    assert values["visa_class"] == "XW-2"
    assert values["sponsor_id"] == "SPN-1042"


def test_value_below_label(tmp_path: Path):
    pdf = tmp_path / "value_below.pdf"
    write_value_below_label(pdf)
    values = _resolved(pdf)
    assert values["applicant_name"] == "Luma Voss"
    assert values["species_code"] == "TRIANGULAN"
    assert values["home_world"] == "Gliese-581g"
    assert values["arrival_date"] == "2026-05-03"
    assert values["declared_purpose"] == "diplomatic"
    assert values["fee_status"] == "waived"


def test_multiline_label_combination(tmp_path: Path):
    pdf = tmp_path / "multiline_label.pdf"
    write_multiline_label(pdf)
    values = _resolved(pdf)
    assert values["declared_purpose"] == "reactor maintenance"
    assert values["fee_status"] == "paid"
    assert values["arrival_date"] == "2026-01-15"
    assert values["applicant_name"] == "Krell Onix"


def test_multiline_fragments_are_combined_as_labels():
    spans = [
        TextSpan("Fee", 0, BoundingBox(68, 100, 90, 111), "native_pdf", 1.0, True),
        TextSpan("Status", 0, BoundingBox(68, 113, 102, 124), "native_pdf", 1.0, True),
        TextSpan("Arrival", 0, BoundingBox(68, 150, 102, 161), "native_pdf", 1.0, True),
        TextSpan("Date", 0, BoundingBox(68, 163, 91, 174), "native_pdf", 1.0, True),
        TextSpan("Declared", 0, BoundingBox(68, 200, 110, 211), "native_pdf", 1.0, True),
        TextSpan("Purpose", 0, BoundingBox(68, 213, 108, 224), "native_pdf", 1.0, True),
    ]
    combined = {
        text.casefold(): tuple(part.text for part in parts)
        for text, parts in _combine_multiline_labels(spans)
    }
    assert combined["fee status"] == ("Fee", "Status")
    assert combined["arrival date"] == ("Arrival", "Date")
    assert combined["declared purpose"] == ("Declared", "Purpose")


def test_swap_trap_does_not_assign_species_to_name(tmp_path: Path):
    pdf = tmp_path / "swap_trap.pdf"
    write_two_column_swap_trap(pdf)
    values = _resolved(pdf)
    assert values["applicant_name"] == "Nova Quill"
    assert values["species_code"] == "ANDROMEDAN"
    assert values["home_world"] == "Europa Station"
    assert values["arrival_date"] == "2026-03-01"
    assert values["declared_purpose"] == "medical consult"
    assert values["fee_status"] == "unpaid"
    # Must not reproduce baseline swaps.
    assert values["applicant_name"] != "ANDROMEDAN"
    assert values["home_world"] != "MED-3"


def test_rejects_label_text_as_values(tmp_path: Path):
    pdf = tmp_path / "labels_only.pdf"
    write_neighboring_labels_only(pdf)
    values = _resolved(pdf)
    assert values["applicant_name"] is None
    assert values["species_code"] is None
    assert values["fee_status"] is None
    assert values["arrival_date"] is None
    assert values["case_id"] == "MIB-200006"


def test_native_same_line_beats_far_decoy(tmp_path: Path):
    pdf = tmp_path / "native_preferred.pdf"
    write_ocr_duplicate_native_preferred(pdf)
    values = _resolved(pdf)
    assert values["species_code"] == "VENUSIAN_MYCELIAL"
    assert values["home_world"] == "Barnard-c"
    assert values["applicant_name"] == "Ixodane Luzarn"
    assert values["fee_status"] == "paid"


def test_native_value_beats_duplicate_tesseract_value():
    spans = [
        TextSpan(
            "FORM I-8090 intake",
            0,
            BoundingBox(50, 40, 300, 52),
            "native_pdf",
            1.0,
            True,
        ),
        TextSpan(
            "Species Code",
            0,
            BoundingBox(68, 160, 130, 172),
            "native_pdf",
            1.0,
            True,
        ),
        TextSpan(
            "VENUSIAN_MYCELIAL",
            0,
            BoundingBox(203, 159, 330, 172),
            "native_pdf",
            1.0,
            True,
        ),
        TextSpan(
            "ORION_GRAYS",
            0,
            BoundingBox(205, 160, 310, 173),
            "tesseract",
            0.86,
            True,
        ),
    ]
    resolved = resolve_fields(extract_spatial_candidates(spans))
    assert resolved["species_code"].value == "VENUSIAN_MYCELIAL"
    assert resolved["species_code"].chosen is not None
    assert resolved["species_code"].chosen.source_type == "native_pdf"


def test_applicant_name_rejects_species_and_visa():
    assert _normalize_applicant_name("ORION_GRAYS") is None
    assert _normalize_applicant_name("XW-2") is None
    assert _normalize_applicant_name("SPN-1042") is None
    assert _normalize_applicant_name("active") is None
    assert _normalize_applicant_name("not active") is None
    assert _normalize_applicant_name("Zed Zarnax") == "Zed Zarnax"
    assert _normalize_applicant_name("[NAME CUT OUT]") is None


def test_split_ocr_name_fragments_are_joined_beside_applicant_label():
    spans = [
        TextSpan(
            "FORM I-8090 intake",
            0,
            BoundingBox(50, 40, 400, 52, "render_pixels"),
            "tesseract",
            0.95,
            True,
        ),
        TextSpan(
            "Applicant:",
            0,
            BoundingBox(111, 202, 179, 219, "render_pixels"),
            "tesseract",
            0.91,
            True,
        ),
        TextSpan(
            "Xannax",
            0,
            BoundingBox(190, 201, 244, 215, "render_pixels"),
            "tesseract",
            0.88,
            True,
        ),
        TextSpan(
            "Qorix",
            0,
            BoundingBox(251, 201, 289, 215, "render_pixels"),
            "tesseract",
            0.86,
            True,
        ),
        TextSpan(
            "Species",
            0,
            BoundingBox(111, 240, 170, 256, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
    ]

    resolved = resolve_fields(extract_spatial_candidates(spans))
    assert resolved["applicant_name"].value == "Xannax Qorix"
    assert resolved["applicant_name"].chosen is not None
    assert "joined_applicant_fragments" in resolved["applicant_name"].chosen.warnings


def test_horizontal_home_world_label_and_value_fragments_are_joined():
    spans = [
        TextSpan(
            "Planetary Registry Extract",
            0,
            BoundingBox(60, 60, 300, 80, "render_pixels"),
            "tesseract",
            0.95,
            True,
        ),
        TextSpan(
            "Home",
            0,
            BoundingBox(110, 282, 152, 296, "render_pixels"),
            "tesseract",
            0.91,
            True,
        ),
        TextSpan(
            "World:",
            0,
            BoundingBox(157, 282, 202, 296, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
        TextSpan(
            "Europa",
            0,
            BoundingBox(210, 282, 260, 296, "render_pixels"),
            "tesseract",
            0.88,
            True,
        ),
        TextSpan(
            "Station",
            0,
            BoundingBox(266, 282, 320, 296, "render_pixels"),
            "tesseract",
            0.87,
            True,
        ),
    ]

    resolved = resolve_fields(extract_spatial_candidates(spans))
    assert resolved["home_world"].value == "Europa Station"
    assert resolved["home_world"].chosen is not None
    assert "joined_home_world_fragments" in resolved["home_world"].chosen.warnings


def test_unknown_home_world_fragments_are_not_joined():
    spans = [
        TextSpan(
            "Home",
            0,
            BoundingBox(110, 282, 152, 296, "render_pixels"),
            "tesseract",
            0.91,
            True,
        ),
        TextSpan(
            "World:",
            0,
            BoundingBox(157, 282, 202, 296, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
        TextSpan(
            "Passport",
            0,
            BoundingBox(210, 282, 270, 296, "render_pixels"),
            "tesseract",
            0.88,
            True,
        ),
        TextSpan(
            "Image",
            0,
            BoundingBox(276, 282, 320, 296, "render_pixels"),
            "tesseract",
            0.87,
            True,
        ),
    ]

    assert resolve_fields(extract_spatial_candidates(spans))["home_world"].value is None


def test_short_fragment_does_not_expand_to_multiword_home_world():
    spans = [
        TextSpan(
            "Home",
            0,
            BoundingBox(110, 282, 152, 296, "render_pixels"),
            "tesseract",
            0.91,
            True,
        ),
        TextSpan(
            "World:",
            0,
            BoundingBox(157, 282, 202, 296, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
        TextSpan(
            "Ze",
            0,
            BoundingBox(210, 320, 230, 334, "render_pixels"),
            "tesseract",
            0.7,
            True,
        ),
    ]

    assert resolve_fields(extract_spatial_candidates(spans))["home_world"].value is None


def test_horizontal_declared_purpose_and_value_fragments_are_joined():
    spans = [
        TextSpan(
            "FORM I-8090 intake",
            0,
            BoundingBox(50, 40, 400, 52, "render_pixels"),
            "tesseract",
            0.95,
            True,
        ),
        TextSpan(
            "Declared",
            0,
            BoundingBox(211, 503, 273, 517, "render_pixels"),
            "tesseract",
            0.91,
            True,
        ),
        TextSpan(
            "Purpose:",
            0,
            BoundingBox(280, 503, 339, 520, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
        TextSpan(
            "cultural",
            0,
            BoundingBox(349, 503, 400, 520, "render_pixels"),
            "tesseract",
            0.88,
            True,
        ),
        TextSpan(
            "exchange",
            0,
            BoundingBox(406, 503, 470, 520, "render_pixels"),
            "tesseract",
            0.87,
            True,
        ),
    ]

    resolved = resolve_fields(extract_spatial_candidates(spans))
    assert resolved["declared_purpose"].value == "cultural exchange"
    assert resolved["declared_purpose"].chosen is not None
    assert "joined_declared_purpose_fragments" in (
        resolved["declared_purpose"].chosen.warnings
    )


def test_short_fragment_does_not_expand_to_multiword_purpose():
    spans = [
        TextSpan(
            "Purpose:",
            0,
            BoundingBox(110, 282, 172, 296, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
        TextSpan(
            "field",
            0,
            BoundingBox(180, 282, 220, 296, "render_pixels"),
            "tesseract",
            0.7,
            True,
        ),
    ]

    assert (
        resolve_fields(extract_spatial_candidates(spans))["declared_purpose"].value
        is None
    )


def test_staggered_damaged_purpose_fragments_are_joined():
    spans = [
        TextSpan(
            "Declared",
            0,
            BoundingBox(178, 514, 247, 553, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
        TextSpan(
            "Purpose",
            0,
            BoundingBox(256, 514, 312, 553, "render_pixels"),
            "tesseract",
            0.9,
            True,
        ),
        TextSpan(
            "archive",
            0,
            BoundingBox(321, 514, 373, 553, "render_pixels"),
            "tesseract",
            0.85,
            True,
        ),
        TextSpan(
            "aude",
            0,
            BoundingBox(379, 512, 419, 545, "render_pixels"),
            "tesseract",
            0.7,
            True,
        ),
    ]

    assert (
        resolve_fields(extract_spatial_candidates(spans))["declared_purpose"].value
        == "archive audit"
    )


def test_reading_order_neighbor_regression_unit():
    """Synthetic spans reproducing the y0 quirk without a PDF."""
    spans = [
        TextSpan("ALPHA_DRACONIAN", 0, BoundingBox(203, 184.3, 320, 195), "native_pdf", 1.0, True),
        TextSpan("Species Code", 0, BoundingBox(68, 185.4, 120, 196), "native_pdf", 1.0, True),
        TextSpan("Solnax Teknax", 0, BoundingBox(203, 160.3, 300, 171), "native_pdf", 1.0, True),
        TextSpan("Applicant", 0, BoundingBox(68, 161.4, 104, 172), "native_pdf", 1.0, True),
        TextSpan("Titan Freeport", 0, BoundingBox(203, 208.3, 300, 219), "native_pdf", 1.0, True),
        TextSpan("Home World", 0, BoundingBox(68, 209.4, 115, 220), "native_pdf", 1.0, True),
        TextSpan("2025-10-30", 0, BoundingBox(203, 280.3, 280, 291), "native_pdf", 1.0, True),
        TextSpan("Arrival Date", 0, BoundingBox(68, 281.4, 113, 292), "native_pdf", 1.0, True),
        TextSpan("paid", 0, BoundingBox(238, 145.0, 270, 156), "native_pdf", 1.0, True),
        TextSpan("Fee Status", 0, BoundingBox(88, 146.0, 128, 157), "native_pdf", 1.0, True),
        TextSpan("FORM I-8090 intake", 0, BoundingBox(50, 40, 400, 52), "native_pdf", 1.0, True),
    ]
    labels = detect_labels(spans, {0: "FORM I-8090 intake Applicant Species"})
    fields = {label.field for label in labels}
    assert {"applicant_name", "species_code", "home_world", "arrival_date", "fee_status"} <= fields

    spatial = extract_spatial_candidates(spans)
    resolved = resolve_fields(spatial)
    assert resolved["applicant_name"].value == "Solnax Teknax"
    assert resolved["species_code"].value == "ALPHA_DRACONIAN"
    assert resolved["home_world"].value == "Titan Freeport"
    assert resolved["arrival_date"].value == "2025-10-30"
    assert resolved["fee_status"].value == "paid"


def test_spatial_does_not_compete_with_stable_regex_fields(tmp_path: Path):
    pdf = tmp_path / "same_line_right.pdf"
    write_same_line_right(pdf)
    spans, _ = extract_with_pymupdf(pdf)
    spatial = extract_spatial_candidates(spans)
    fields = {c.field for c in spatial}
    assert "visa_class" not in fields
    assert "sponsor_id" not in fields
    assert "risk_flags" not in fields
