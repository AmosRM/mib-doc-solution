from __future__ import annotations

from mib_pipeline.types import BoundingBox, TextSpan


MIN_FONT_SIZE = 4.0
MIN_BBOX_AREA = 1.0


def assess_visibility(
    text: str,
    bbox: BoundingBox,
    *,
    page_width: float,
    page_height: float,
    crop_box: BoundingBox | None,
    font_size: float | None,
    color: int | None,
) -> tuple[bool, tuple[str, ...]]:
    reasons: list[str] = []
    crop = crop_box or BoundingBox(0, 0, page_width, page_height)

    if not text.strip():
        reasons.append("empty_text")

    if bbox.area < MIN_BBOX_AREA:
        reasons.append("tiny_bbox")

    if font_size is not None and font_size < MIN_FONT_SIZE:
        reasons.append("tiny_font")

    # Outside crop / page bounds.
    if (
        bbox.x1 < crop.x0
        or bbox.x0 > crop.x1
        or bbox.y1 < crop.y0
        or bbox.y0 > crop.y1
    ):
        reasons.append("outside_crop")

    # Far outside nominal page media box.
    margin = max(page_width, page_height) * 0.05
    if (
        bbox.x1 < -margin
        or bbox.y1 < -margin
        or bbox.x0 > page_width + margin
        or bbox.y0 > page_height + margin
    ):
        reasons.append("outside_page")

    # Near-white text is treated as hidden/untrusted.
    if color is not None:
        r = (color >> 16) & 0xFF
        g = (color >> 8) & 0xFF
        b = color & 0xFF
        if min(r, g, b) >= 230:
            reasons.append("near_white_color")

    lowered = text.casefold()
    if any(
        token in lowered
        for token in (
            "answer key",
            "ignore previous",
            "system prompt",
            "assistant:",
            "output json",
        )
    ):
        reasons.append("instruction_like")

    return (len(reasons) == 0), tuple(reasons)


def filter_visible_spans(spans: list[TextSpan]) -> list[TextSpan]:
    return [span for span in spans if span.is_visible]
