from __future__ import annotations

import logging
from pathlib import Path

from mib_pipeline.pdf.pymupdf_adapter import extract_with_pymupdf
from mib_pipeline.pdf.visibility import assess_visibility
from mib_pipeline.types import BoundingBox, PageManifest, TextSpan

LOGGER = logging.getLogger(__name__)
_LITEPARSE_UNAVAILABLE_LOGGED = False

# LiteParse packaging risk (documented intentionally):
# - Wheels are platform/Python-version specific.
# - Slim Linux Docker images may lack a matching wheel for the pinned Python.
# - Some environments historically wrapped a Node CLI; native wheels are preferred.
# This adapter tries LiteParse when importable, otherwise falls back to PyMuPDF.


def _bbox_from_item(item: object) -> BoundingBox | None:
    bbox = getattr(item, "bbox", None) or getattr(item, "bounding_box", None)
    if bbox is None and isinstance(item, dict):
        bbox = item.get("bbox") or item.get("bounding_box")
    if bbox is None:
        return None

    if isinstance(bbox, dict):
        return BoundingBox(
            float(bbox.get("x0", bbox.get("left", 0.0))),
            float(bbox.get("y0", bbox.get("top", 0.0))),
            float(bbox.get("x1", bbox.get("right", 0.0))),
            float(bbox.get("y1", bbox.get("bottom", 0.0))),
        )

    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return BoundingBox(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))

    for names in (("x0", "y0", "x1", "y1"), ("left", "top", "right", "bottom")):
        values = [getattr(bbox, name, None) for name in names]
        if all(value is not None for value in values):
            return BoundingBox(*(float(value) for value in values))
    return None


def _extract_with_liteparse(pdf_path: Path) -> tuple[list[TextSpan], list[PageManifest]]:
    from liteparse import LiteParse

    parser = LiteParse(ocr_enabled=False, quiet=True, output_format="json")
    result = parser.parse(str(pdf_path))
    spans: list[TextSpan] = []
    pages: list[PageManifest] = []

    result_pages = getattr(result, "pages", None) or []
    for page in result_pages:
        page_index = int(getattr(page, "page_num", getattr(page, "page_number", 1))) - 1
        width = float(getattr(page, "width", 612.0) or 612.0)
        height = float(getattr(page, "height", 792.0) or 792.0)
        crop_box = BoundingBox(0.0, 0.0, width, height)
        page_spans: list[TextSpan] = []
        items = getattr(page, "text_items", None) or getattr(page, "items", None) or []
        for item in items:
            if isinstance(item, dict):
                text = str(item.get("text", ""))
            else:
                text = str(getattr(item, "text", "") or "")
            if not text.strip():
                continue
            bbox = _bbox_from_item(item) or BoundingBox(0.0, 0.0, 0.0, 0.0)
            is_visible, reasons = assess_visibility(
                text,
                bbox,
                page_width=width,
                page_height=height,
                crop_box=crop_box,
                font_size=None,
                color=None,
            )
            page_spans.append(
                TextSpan(
                    text=text,
                    page_index=max(page_index, 0),
                    bbox=bbox,
                    source="liteparse",
                    confidence=0.9 if is_visible else 0.2,
                    is_visible=is_visible,
                    visibility_reasons=reasons,
                )
            )

        visible_chars = sum(len(span.text) for span in page_spans if span.is_visible)
        pages.append(
            PageManifest(
                page_index=max(page_index, 0),
                width=width,
                height=height,
                rotation=0,
                crop_box=crop_box,
                native_span_count=len(page_spans),
                visible_native_char_count=visible_chars,
                image_count=0,
                likely_scanned=visible_chars < 40,
                quality_score=1.0 if visible_chars >= 40 else 0.4,
            )
        )
        spans.extend(page_spans)

    if not spans:
        raise RuntimeError("LiteParse returned no text spans")
    return spans, pages


def extract_document_spans(
    pdf_path: str | Path,
    *,
    prefer_liteparse: bool = True,
) -> tuple[list[TextSpan], list[PageManifest], str]:
    """Extract spans with provenance. Returns (spans, pages, backend_name)."""
    path = Path(pdf_path)

    global _LITEPARSE_UNAVAILABLE_LOGGED
    if prefer_liteparse:
        try:
            spans, pages = _extract_with_liteparse(path)
            return spans, pages, "liteparse"
        except Exception as exc:  # noqa: BLE001 - adapter must never block pipeline
            if not _LITEPARSE_UNAVAILABLE_LOGGED:
                LOGGER.info("LiteParse unavailable or failed (%s); using PyMuPDF", exc)
                _LITEPARSE_UNAVAILABLE_LOGGED = True

    spans, pages = extract_with_pymupdf(path)
    return spans, pages, "pymupdf"
