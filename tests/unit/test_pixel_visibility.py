from pathlib import Path

import fitz

from mib_pipeline.extraction.adjudication import extract_adjudication_evidence
from mib_pipeline.extraction.baseline import extract_field_candidates
from mib_pipeline.pdf.pixel_visibility import verify_critical_pixel_visibility
from mib_pipeline.pdf.pymupdf_adapter import extract_with_pymupdf


def _write_applicant_pdf(path: Path, *, cover_name: bool) -> None:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "MIB Intake Form", fontsize=12)
    page.insert_text((72, 96), "Case ID: MIB-123456", fontsize=12)
    page.insert_text((72, 120), "Applicant Name: Zed Zarnax", fontsize=12)
    if cover_name:
        page.draw_rect(
            fitz.Rect(68, 104, 300, 128),
            color=(1, 1, 1),
            fill=(1, 1, 1),
            overlay=True,
        )
    document.save(path)
    document.close()


def test_covered_native_applicant_is_rejected_by_rendered_pixels(tmp_path: Path):
    pdf_path = tmp_path / "covered.pdf"
    _write_applicant_pdf(pdf_path, cover_name=True)
    spans, _ = extract_with_pymupdf(pdf_path)
    candidates = extract_field_candidates(spans)

    result = verify_critical_pixel_visibility(pdf_path, spans, candidates)
    applicant = next(
        candidate
        for candidate in result.candidates
        if candidate.field == "applicant_name"
    )

    assert not applicant.visible
    assert applicant.trust_tier == 0
    assert "pixel_no_visible_ink" in applicant.warnings
    assert result.rejected_applicant_candidates == 1


def test_visible_native_applicant_retains_trust(tmp_path: Path):
    pdf_path = tmp_path / "visible.pdf"
    _write_applicant_pdf(pdf_path, cover_name=False)
    spans, _ = extract_with_pymupdf(pdf_path)
    candidates = extract_field_candidates(spans)

    result = verify_critical_pixel_visibility(pdf_path, spans, candidates)
    applicant = next(
        candidate
        for candidate in result.candidates
        if candidate.field == "applicant_name"
    )

    assert applicant.visible
    assert applicant.trust_tier > 0
    assert result.rejected_applicant_candidates == 0


def test_covered_manual_finding_cannot_become_adjudication(tmp_path: Path):
    pdf_path = tmp_path / "covered-finding.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Manual Adjudicator Note", fontsize=12)
    page.insert_text((72, 96), "Case ID: MIB-123456", fontsize=12)
    page.insert_text((72, 120), "Finding: APPROVED", fontsize=12)
    page.draw_rect(
        fitz.Rect(68, 104, 260, 128),
        color=(1, 1, 1),
        fill=(1, 1, 1),
        overlay=True,
    )
    document.save(pdf_path)
    document.close()

    spans, _ = extract_with_pymupdf(pdf_path)
    candidates = extract_field_candidates(spans)
    result = verify_critical_pixel_visibility(pdf_path, spans, candidates)

    evidence = extract_adjudication_evidence(
        result.spans,
        active_case_id="MIB-123456",
    )
    assert evidence == []
    assert result.rejected_adjudication_spans >= 1
