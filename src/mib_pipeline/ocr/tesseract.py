from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops, ImageOps
from rapidfuzz import fuzz

from mib_pipeline.pdf.render import render_page_png
from mib_pipeline.types import BoundingBox, PageManifest, TextSpan

LOGGER = logging.getLogger(__name__)

# Selective OCR triggers — never OCR every page unconditionally.
MIN_VISIBLE_CHARS_FOR_SKIP = 80
CRITICAL_ANCHORS = (
    "case id",
    "case_id",
    "applicant",
    "species",
    "home world",
    "visa",
    "sponsor",
    "arrival",
    "purpose",
    "risk",
    "fee",
)
FEE_OCR_MARKERS = ("receipt", "status")
MANUAL_VARIANT_DPI = 240
MANUAL_TOP_FRACTION = 0.48
MANUAL_ROUTE_TOKEN_MIN_SCORE = 65.0
FEE_ROW_TOP_FRACTION = 0.30
FEE_ROW_THRESHOLD = 180
RISK_ROW_TOP_FRACTION = 0.34
RISK_ROW_THRESHOLD = 180


def page_needs_ocr(page: PageManifest, visible_text: str) -> bool:
    if page.likely_scanned:
        return True
    if page.visible_native_char_count < MIN_VISIBLE_CHARS_FOR_SKIP:
        return True
    lowered = visible_text.casefold()
    missing_anchors = sum(1 for anchor in CRITICAL_ANCHORS if anchor not in lowered)
    return missing_anchors >= 6


def _ocr_image(
    image: Image.Image,
    *,
    page_index: int,
    config: str,
    variant: str | None = None,
    y_offset: float = 0.0,
) -> list[TextSpan]:
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:  # pragma: no cover - dependency should exist in runtime
        LOGGER.warning("pytesseract unavailable: %s", exc)
        return []

    try:
        data = pytesseract.image_to_data(image, output_type=Output.DICT, config=config)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Tesseract OCR failed on page %s: %s", page_index, exc)
        return []

    spans: list[TextSpan] = []
    n = len(data.get("text", []))
    for i in range(n):
        text = str(data["text"][i] or "").strip()
        if not text:
            continue
        conf_raw = data.get("conf", ["-1"])[i]
        try:
            conf = float(conf_raw)
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 0:
            continue
        x = float(data["left"][i])
        y = float(data["top"][i]) + y_offset
        w = float(data["width"][i])
        h = float(data["height"][i])
        spans.append(
            TextSpan(
                text=text,
                page_index=page_index,
                bbox=BoundingBox(x, y, x + w, y + h, coordinate_space="render_pixels"),
                source="tesseract",
                confidence=max(0.0, min(1.0, conf / 100.0)),
                is_visible=True,
                visibility_reasons=(
                    (f"ocr_variant:{variant}",) if variant is not None else ()
                ),
            )
        )
    return spans


def ocr_png_bytes(png_bytes: bytes, *, page_index: int = 0) -> list[TextSpan]:
    image = Image.open(BytesIO(png_bytes))
    return _ocr_image(image, page_index=page_index, config="--psm 6")


def _best_token_score(text: str, target: str) -> float:
    tokens = [
        token
        for token in (
            "".join(character for character in raw.casefold() if character.isalpha())
            for raw in text.split()
        )
        if token
    ]
    return max((fuzz.ratio(token, target) for token in tokens), default=0.0)


def page_might_have_manual_note(ocr_spans: list[TextSpan]) -> bool:
    """Route only OCR pages with visible fragments of manual-note grammar."""
    text = " ".join(span.text for span in ocr_spans)
    if not text:
        return False
    finding = _best_token_score(text, "finding")
    adjudicator = _best_token_score(text, "adjudicator")
    manual = _best_token_score(text, "manual")
    reason = _best_token_score(text, "reason")
    decision = max(
        _best_token_score(text, "approved"),
        _best_token_score(text, "denied"),
        _best_token_score(text, "needsreview"),
    )
    approval_reason = (
        _best_token_score(text, "clean") >= 60.0
        and _best_token_score(text, "exception") >= 60.0
        and _best_token_score(text, "packet") >= 75.0
    )
    return (
        finding >= MANUAL_ROUTE_TOKEN_MIN_SCORE
        or (
            adjudicator >= MANUAL_ROUTE_TOKEN_MIN_SCORE
            and manual >= MANUAL_ROUTE_TOKEN_MIN_SCORE
        )
        or (reason >= 80.0 and decision >= 75.0)
        or approval_reason
    )


def manual_note_ocr_variants(
    png_bytes: bytes,
    *,
    page_index: int,
) -> list[TextSpan]:
    """Run constrained OCR variants used only for manual-note adjudication."""
    image = Image.open(BytesIO(png_bytes))
    grayscale = ImageOps.autocontrast(image.convert("L"))
    top_height = max(1, round(grayscale.height * MANUAL_TOP_FRACTION))
    top = grayscale.crop((0, 0, grayscale.width, top_height))
    return [
        *_ocr_image(
            grayscale,
            page_index=page_index,
            config="--psm 11",
            variant="manual_sparse",
        ),
        *_ocr_image(
            top,
            page_index=page_index,
            config="--psm 6",
            variant="manual_top",
        ),
    ]


def fee_row_ocr_variants(
    png_bytes: bytes,
    *,
    page_index: int,
) -> list[tuple[str, str, list[TextSpan]]]:
    """OCR a bounded receipt region with independent preprocessing families."""
    image = Image.open(BytesIO(png_bytes))
    grayscale = ImageOps.autocontrast(image.convert("L"))
    top_height = max(1, round(grayscale.height * FEE_ROW_TOP_FRACTION))
    grayscale_top = grayscale.crop((0, 0, grayscale.width, top_height))
    threshold_top = grayscale_top.point(
        lambda value: 0 if value < FEE_ROW_THRESHOLD else 255
    )
    variants = (
        ("grayscale", "fee_gray_block", grayscale_top, "--psm 6"),
        ("grayscale", "fee_gray_sparse", grayscale_top, "--psm 11"),
        ("threshold", "fee_threshold_block", threshold_top, "--psm 6"),
        ("threshold", "fee_threshold_sparse", threshold_top, "--psm 11"),
    )
    return [
        (
            family,
            variant,
            _ocr_image(
                variant_image,
                page_index=page_index,
                config=config,
                variant=variant,
            ),
        )
        for family, variant, variant_image, config in variants
    ]


def risk_row_ocr_variants(
    png_bytes: bytes,
    *,
    page_index: int,
) -> list[tuple[str, str, list[TextSpan]]]:
    """OCR a bounded biometric region with independent preprocessing families."""
    image = Image.open(BytesIO(png_bytes))
    grayscale = ImageOps.autocontrast(image.convert("L"))
    top_height = max(1, round(grayscale.height * RISK_ROW_TOP_FRACTION))
    grayscale_top = grayscale.crop((0, 0, grayscale.width, top_height))
    threshold_top = grayscale_top.point(
        lambda value: 0 if value < RISK_ROW_THRESHOLD else 255
    )
    variants = (
        ("grayscale", "risk_gray_block", grayscale_top, "--psm 6"),
        ("grayscale", "risk_gray_sparse", grayscale_top, "--psm 11"),
        ("threshold", "risk_threshold_block", threshold_top, "--psm 6"),
        ("threshold", "risk_threshold_sparse", threshold_top, "--psm 11"),
    )
    return [
        (
            family,
            variant,
            _ocr_image(
                variant_image,
                page_index=page_index,
                config=config,
                variant=variant,
            ),
        )
        for family, variant, variant_image, config in variants
    ]


def maybe_ocr_manual_note_pages(
    pdf_path: str | Path,
    pages: list[PageManifest],
    default_ocr_spans: list[TextSpan],
    *,
    dpi: int = MANUAL_VARIANT_DPI,
) -> list[TextSpan]:
    """Add OCR variants only to low-native pages suggesting a manual note.

    These spans are intentionally returned separately so callers can expose
    them to adjudication extraction without changing generic field candidates.
    """
    routed: list[TextSpan] = []
    for page in pages:
        if page.visible_native_char_count >= MIN_VISIBLE_CHARS_FOR_SKIP:
            continue
        page_default = [
            span
            for span in default_ocr_spans
            if span.page_index == page.page_index and span.is_visible
        ]
        if not page_might_have_manual_note(page_default):
            continue
        LOGGER.debug("Manual-note OCR variants on page %s of %s", page.page_index, pdf_path)
        png = render_page_png(pdf_path, page.page_index, dpi=dpi)
        routed.extend(manual_note_ocr_variants(png, page_index=page.page_index))
    return routed


def _is_sample_denial_ocr(text: str) -> bool:
    compact = "".join(character for character in text.casefold() if character.isalpha())
    if not compact:
        return False
    return (
        fuzz.ratio(compact, "sampledenial") >= 65
        or fuzz.partial_ratio(compact, "sample") >= 65
        or fuzz.partial_ratio(compact, "denial") >= 85
    )


def sample_denial_watermark_span(
    png_bytes: bytes,
    *,
    page_index: int,
) -> TextSpan | None:
    """Recover faint red SAMPLE DENIAL text as a canonical visible marker."""
    try:
        import pytesseract
    except ImportError:
        return None

    image = Image.open(BytesIO(png_bytes)).convert("RGB")
    red, green, blue = image.split()
    red_green = ImageChops.subtract(red, green)
    red_blue = ImageChops.subtract(red, blue)
    green_mask = red_green.point(lambda value: 0 if value >= 8 else 255)
    blue_mask = red_blue.point(lambda value: 0 if value >= 8 else 255)
    mask = ImageChops.lighter(green_mask, blue_mask)
    try:
        raw_text = pytesseract.image_to_string(mask, config="--psm 11")
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Tesseract watermark OCR failed on page %s: %s", page_index, exc)
        return None
    if not _is_sample_denial_ocr(raw_text):
        return None
    return TextSpan(
        text="SAMPLE DENIAL",
        page_index=page_index,
        bbox=BoundingBox(
            0.0,
            0.0,
            float(image.width),
            float(image.height),
            coordinate_space="render_pixels",
        ),
        source="tesseract",
        confidence=0.8,
        is_visible=True,
        visibility_reasons=(),
    )


def maybe_ocr_pages(
    pdf_path: str | Path,
    pages: list[PageManifest],
    native_spans: list[TextSpan],
    *,
    dpi: int = 180,
) -> list[TextSpan]:
    """OCR only pages where native visible text looks insufficient."""
    ocr_spans: list[TextSpan] = []
    for page in pages:
        page_native = [s for s in native_spans if s.page_index == page.page_index and s.is_visible]
        visible_text = " ".join(span.text for span in page_native)
        if not page_needs_ocr(page, visible_text):
            continue
        LOGGER.debug("OCR page %s of %s", page.page_index, pdf_path)
        png = render_page_png(pdf_path, page.page_index, dpi=dpi)
        page_ocr = ocr_png_bytes(png, page_index=page.page_index)
        ocr_spans.extend(page_ocr)
        page_ocr_text = " ".join(span.text for span in page_ocr).casefold()
        if "fee" in page_ocr_text and any(
            marker in page_ocr_text for marker in FEE_OCR_MARKERS
        ):
            watermark = sample_denial_watermark_span(
                png,
                page_index=page.page_index,
            )
            if watermark is not None:
                ocr_spans.append(watermark)
    return ocr_spans
