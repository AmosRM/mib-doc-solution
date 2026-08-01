from __future__ import annotations

from pathlib import Path

import fitz

from mib_pipeline.pdf.visibility import assess_visibility
from mib_pipeline.types import BoundingBox, PageManifest, TextSpan


def extract_with_pymupdf(pdf_path: str | Path) -> tuple[list[TextSpan], list[PageManifest]]:
    path = Path(pdf_path)
    spans: list[TextSpan] = []
    pages: list[PageManifest] = []

    with fitz.open(path) as doc:
        for page_index, page in enumerate(doc):
            crop = page.cropbox
            crop_box = BoundingBox(crop.x0, crop.y0, crop.x1, crop.y1)
            page_width = float(page.rect.width)
            page_height = float(page.rect.height)
            image_count = len(page.get_images(full=True))
            page_spans: list[TextSpan] = []

            text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            for block in text_dict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = str(span.get("text", ""))
                        if not text.strip():
                            continue
                        x0, y0, x1, y1 = span.get("bbox", (0, 0, 0, 0))
                        bbox = BoundingBox(float(x0), float(y0), float(x1), float(y1))
                        font_size = float(span.get("size") or 0.0) or None
                        color = span.get("color")
                        if color is not None:
                            color = int(color)
                        is_visible, reasons = assess_visibility(
                            text,
                            bbox,
                            page_width=page_width,
                            page_height=page_height,
                            crop_box=crop_box,
                            font_size=font_size,
                            color=color,
                        )
                        page_spans.append(
                            TextSpan(
                                text=text,
                                page_index=page_index,
                                bbox=bbox,
                                source="native_pdf",
                                confidence=1.0 if is_visible else 0.2,
                                is_visible=is_visible,
                                visibility_reasons=reasons,
                                font_size=font_size,
                                color=color,
                            )
                        )

            visible_chars = sum(len(s.text) for s in page_spans if s.is_visible)
            likely_scanned = visible_chars < 40 and image_count > 0
            pages.append(
                PageManifest(
                    page_index=page_index,
                    width=page_width,
                    height=page_height,
                    rotation=int(page.rotation),
                    crop_box=crop_box,
                    native_span_count=len(page_spans),
                    visible_native_char_count=visible_chars,
                    image_count=image_count,
                    likely_scanned=likely_scanned,
                    quality_score=1.0 if visible_chars >= 40 else 0.4,
                )
            )
            spans.extend(page_spans)

    return spans, pages
