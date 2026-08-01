from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import fitz
from PIL import Image

from mib_pipeline.types import BoundingBox, EvidenceCandidate, TextSpan

PIXEL_VISIBILITY_DPI = 144
MIN_TONAL_SPREAD = 20
PIXEL_HIDDEN_WARNING = "pixel_no_visible_ink"

_MANUAL_PAGE_RE = re.compile(
    r"\bmanual\b.*\badjudicator\b.*\bnote\b",
    re.IGNORECASE,
)
_MANUAL_CRITICAL_SPAN_RE = re.compile(
    r"\b(?:manual|adjudicator|finding|approved|denied|needs[\s_]+review)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PixelVisibilityResult:
    spans: list[TextSpan]
    candidates: list[EvidenceCandidate]
    checked_applicant_candidates: int = 0
    rejected_applicant_candidates: int = 0
    checked_adjudication_spans: int = 0
    rejected_adjudication_spans: int = 0
    render_failures: int = 0


def _percentile(histogram: list[int], fraction: float) -> int:
    target = sum(histogram) * fraction
    cumulative = 0
    for value, count in enumerate(histogram):
        cumulative += count
        if cumulative >= target:
            return value
    return 255


def _tonal_spread(image: Image.Image, bbox: BoundingBox, scale: float) -> int:
    left = max(0, int(bbox.x0 * scale) - 2)
    top = max(0, int(bbox.y0 * scale) - 2)
    right = min(image.width, int(bbox.x1 * scale) + 2)
    bottom = min(image.height, int(bbox.y1 * scale) + 2)
    if right <= left or bottom <= top:
        return 0
    histogram = image.crop((left, top, right, bottom)).histogram()
    return _percentile(histogram, 0.95) - _percentile(histogram, 0.05)


def verify_critical_pixel_visibility(
    pdf_path: str | Path,
    spans: list[TextSpan],
    candidates: list[EvidenceCandidate],
) -> PixelVisibilityResult:
    """Fail closed when decisive native text has no rendered pixel contrast.

    This deliberately covers only applicant candidates and the exact header /
    finding tokens needed for a manual adjudication. OCR evidence is already
    derived from rendered pixels and does not need this check.
    """
    applicant_indexes = [
        index
        for index, candidate in enumerate(candidates)
        if (
            candidate.field == "applicant_name"
            and candidate.visible
            and candidate.source_type in {"native_pdf", "liteparse"}
            and candidate.bbox is not None
            and candidate.bbox.coordinate_space == "pdf_points"
        )
    ]

    native_text_by_page: dict[int, list[str]] = {}
    for span in spans:
        if span.is_visible and span.source in {"native_pdf", "liteparse"}:
            native_text_by_page.setdefault(span.page_index, []).append(span.text)
    manual_pages = {
        page_index
        for page_index, parts in native_text_by_page.items()
        if _MANUAL_PAGE_RE.search(" ".join(parts))
    }
    adjudication_span_indexes = [
        index
        for index, span in enumerate(spans)
        if (
            span.page_index in manual_pages
            and span.is_visible
            and span.source in {"native_pdf", "liteparse"}
            and span.bbox.coordinate_space == "pdf_points"
            and _MANUAL_CRITICAL_SPAN_RE.search(span.text)
        )
    ]

    pages_to_render = {
        candidates[index].page_index for index in applicant_indexes
    } | {spans[index].page_index for index in adjudication_span_indexes}
    if not pages_to_render:
        return PixelVisibilityResult(spans=spans, candidates=candidates)

    scale = PIXEL_VISIBILITY_DPI / 72.0
    rendered: dict[int, Image.Image | None] = {}
    render_failures = 0
    path = Path(pdf_path)
    with fitz.open(path) as document:
        for page_index in pages_to_render:
            try:
                pixmap = document[page_index].get_pixmap(
                    matrix=fitz.Matrix(scale, scale),
                    colorspace=fitz.csGRAY,
                    alpha=False,
                )
                rendered[page_index] = Image.frombytes(
                    "L",
                    (pixmap.width, pixmap.height),
                    pixmap.samples,
                )
            except (IndexError, RuntimeError, ValueError):
                rendered[page_index] = None
                render_failures += 1

    updated_candidates = list(candidates)
    rejected_applicants = 0
    for index in applicant_indexes:
        candidate = candidates[index]
        image = rendered.get(candidate.page_index)
        assert candidate.bbox is not None
        visible = (
            image is not None
            and _tonal_spread(image, candidate.bbox, scale) >= MIN_TONAL_SPREAD
        )
        if not visible:
            rejected_applicants += 1
            updated_candidates[index] = replace(
                candidate,
                visible=False,
                trust_tier=0,
                warnings=candidate.warnings + (PIXEL_HIDDEN_WARNING,),
            )

    updated_spans = list(spans)
    rejected_adjudication = 0
    for index in adjudication_span_indexes:
        span = spans[index]
        image = rendered.get(span.page_index)
        visible = (
            image is not None
            and _tonal_spread(image, span.bbox, scale) >= MIN_TONAL_SPREAD
        )
        if not visible:
            rejected_adjudication += 1
            updated_spans[index] = replace(
                span,
                is_visible=False,
                confidence=0.2,
                visibility_reasons=span.visibility_reasons
                + (PIXEL_HIDDEN_WARNING,),
            )

    return PixelVisibilityResult(
        spans=updated_spans,
        candidates=updated_candidates,
        checked_applicant_candidates=len(applicant_indexes),
        rejected_applicant_candidates=rejected_applicants,
        checked_adjudication_spans=len(adjudication_span_indexes),
        rejected_adjudication_spans=rejected_adjudication,
        render_failures=render_failures,
    )
