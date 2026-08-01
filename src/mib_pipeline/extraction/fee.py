"""Constrained extraction of effective fee status from visible fee receipts."""

from __future__ import annotations

import re
from collections import defaultdict
from io import BytesIO

from PIL import Image, ImageOps
from rapidfuzz import fuzz

from mib_pipeline.extraction import baseline as nb
from mib_pipeline.types import BoundingBox, EvidenceCandidate, TextSpan

FEE_RECEIPT_RE = re.compile(r"\bMIB\s+Fee\s+Receipt\b", re.IGNORECASE)
FEE_RECEIPT_FUZZY_MIN = 85.0
FEE_RECEIPT_ROUTE_MIN = 60.0
SAMPLE_DENIAL_RE = re.compile(r"\bSAMPLE\s+DENIAL\b", re.IGNORECASE)
FEE_STATUS_RE = re.compile(
    r"\bFee\s+St[a-z0-9]{3,6}\s*[:#-]?\s*(?:\[\s*)?([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
OCR_FEE_STATUS_RE = re.compile(
    r"\b(?:f[eoa]{1,2}\s+)?st[a-z0-9]{2,8}\s*[:#.-]?\s*"
    r"(?:\[\s*)?([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
AMOUNT_RE = re.compile(
    r"\bAmount\s*[:#-]?\s*\$?\s*([0-9OoIl.,]+)",
    re.IGNORECASE,
)
WAIVER_RE = re.compile(
    r"\bWaiver\s+Code\s*[:#-]?\s*([A-Za-z0-9/_-]+)",
    re.IGNORECASE,
)


def _ordered_text(spans: list[TextSpan]) -> str:
    if not spans:
        return ""
    tolerance = 10.0 if spans[0].bbox.coordinate_space == "render_pixels" else 4.0
    lines: list[tuple[float, list[TextSpan]]] = []
    for span in sorted(
        spans,
        key=lambda item: ((item.bbox.y0 + item.bbox.y1) / 2, item.bbox.x0),
    ):
        center_y = (span.bbox.y0 + span.bbox.y1) / 2
        if lines and abs(center_y - lines[-1][0]) <= tolerance:
            previous_y, parts = lines[-1]
            parts.append(span)
            lines[-1] = (
                (previous_y * (len(parts) - 1) + center_y) / len(parts),
                parts,
            )
        else:
            lines.append((center_y, [span]))
    return nb.normalize_ws(
        " ".join(
            part.text
            for _, line_spans in lines
            for part in sorted(line_spans, key=lambda item: item.bbox.x0)
        )
    )


def _merge_bboxes(spans: list[TextSpan]) -> BoundingBox | None:
    if not spans:
        return None
    return BoundingBox(
        min(span.bbox.x0 for span in spans),
        min(span.bbox.y0 for span in spans),
        max(span.bbox.x1 for span in spans),
        max(span.bbox.y1 for span in spans),
        spans[0].bbox.coordinate_space,
    )


def _normalize_ocr_status(raw: str | None) -> str | None:
    if not raw:
        return None
    token = re.sub(r"[^a-z01l]", "", raw.casefold())
    token = token.replace("0", "o").replace("1", "i").replace("l", "i")
    if token in {"paid", "waived", "unpaid", "unknown"}:
        return token
    if token in {"obscured", "statusobscured"}:
        return None
    ranked = sorted(
        (
            (status, fuzz.ratio(token, status))
            for status in ("paid", "waived", "unpaid", "unknown")
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    if ranked[0][1] >= 75 and ranked[0][1] - ranked[1][1] >= 10:
        return ranked[0][0]
    return None


def _parse_amount(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = raw.replace(",", "").replace("O", "0").replace("o", "0")
    cleaned = cleaned.replace("I", "1").replace("l", "1")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _compact(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalpha())


def _has_fuzzy_receipt_header(text: str) -> bool:
    return (
        fuzz.partial_ratio(_compact(text[:300]), "mibfeereceipt")
        >= FEE_RECEIPT_FUZZY_MIN
    )


def fee_receipt_context_pages(spans: list[TextSpan]) -> list[int]:
    """Route only pages with source-consistent receipt-like text."""
    visible_by_page_source: dict[tuple[int, str], list[TextSpan]] = defaultdict(list)
    for span in spans:
        if span.is_visible:
            visible_by_page_source[(span.page_index, span.source)].append(span)
    return sorted(
        {
            page_index
            for (page_index, _), source_spans in visible_by_page_source.items()
            if fuzz.partial_ratio(
                _compact(_ordered_text(source_spans)[:300]),
                "mibfeereceipt",
            )
            >= FEE_RECEIPT_ROUTE_MIN
        }
    )


def visible_case_ids_on_page(
    spans: list[TextSpan],
    *,
    page_index: int,
) -> set[str]:
    return {
        normalized
        for span in spans
        if span.is_visible and span.page_index == page_index
        for match in nb.CASE_ID_RE.finditer(span.text)
        if (normalized := nb.normalize_case_id(match.group(0))) is not None
    }


def _repeated_case_id(text: str) -> str | None:
    matches = nb.CASE_ID_RE.findall(text)
    if len(matches) < 2 or len(set(matches)) != 1:
        return None
    return f"MIB-{matches[0]}"


def _effective_status(
    displayed_status: str | None,
    amount: float | None,
    waiver_code: str | None,
) -> tuple[str | None, str]:
    waiver = re.sub(r"[^A-Z0-9]", "", (waiver_code or "").upper())
    if waiver == "DIPWAIVER":
        return "waived", "fee_receipt_effective"

    # A positive recorded payment is stronger than a crossed-out, obscured, or
    # stale status cell. The training receipts consistently use $809.00 for a
    # completed payment.
    if amount is not None and amount > 0:
        return "paid", "fee_receipt_effective"

    # A zero-dollar receipt with no waiver cannot prove "paid" or "waived".
    # Preserve an explicit unpaid status; otherwise expose the uncertainty.
    if amount == 0 and displayed_status in {"paid", "waived"}:
        return "unknown", "fee_receipt_effective"

    if displayed_status is not None:
        return displayed_status, "fee_receipt_status"
    return None, "fee_receipt_status"


def _longest_dark_run(values: list[int], *, threshold: int = 100) -> int:
    longest = 0
    current = 0
    for value in values:
        if value < threshold:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _bbox_has_horizontal_strike(
    png_bytes: bytes,
    bbox: BoundingBox,
) -> bool:
    """Detect a continuous dark stroke crossing the status token."""
    image = ImageOps.autocontrast(Image.open(BytesIO(png_bytes)).convert("L"))
    pad_x = max(2, round((bbox.x1 - bbox.x0) * 0.08))
    pad_y = max(2, round((bbox.y1 - bbox.y0) * 0.20))
    left = max(0, round(bbox.x0) - pad_x)
    right = min(image.width, round(bbox.x1) + pad_x)
    top = max(0, round(bbox.y0) - pad_y)
    bottom = min(image.height, round(bbox.y1) + pad_y)
    if right <= left or bottom <= top:
        return True
    crop = image.crop((left, top, right, bottom))
    central_top = max(0, round(crop.height * 0.2))
    central_bottom = min(crop.height, round(crop.height * 0.8))
    required_run = max(1, round(crop.width * 0.65))
    pixels = crop.load()
    return any(
        _longest_dark_run([pixels[x, y] for x in range(crop.width)])
        >= required_run
        for y in range(central_top, central_bottom)
    )


def _variant_fee_status(
    spans: list[TextSpan],
    *,
    active_case_id: str,
    require_variant_case_id: bool = True,
) -> tuple[str, TextSpan, float | None, str | None] | None:
    text = _ordered_text(spans)
    if not _has_fuzzy_receipt_header(text):
        return None
    case_ids = {
        normalized
        for match in nb.CASE_ID_RE.finditer(text)
        if (normalized := nb.normalize_case_id(match.group(0))) is not None
    }
    if require_variant_case_id and case_ids != {active_case_id}:
        return None

    status_match = FEE_STATUS_RE.search(text) or OCR_FEE_STATUS_RE.search(text)
    status = _normalize_ocr_status(
        status_match.group(1) if status_match else None
    )
    if status is None:
        return None
    status_spans = [
        span
        for span in spans
        if _normalize_ocr_status(span.text) == status
    ]
    if not status_spans:
        return None
    status_span = max(
        status_spans,
        key=lambda span: span.confidence or 0.0,
    )
    amount_match = AMOUNT_RE.search(text)
    waiver_match = WAIVER_RE.search(text)
    return (
        status,
        status_span,
        _parse_amount(amount_match.group(1) if amount_match else None),
        waiver_match.group(1) if waiver_match else None,
    )


def extract_agreed_fee_candidate(
    variants: list[tuple[str, str, list[TextSpan]]],
    *,
    png_bytes: bytes,
    active_case_id: str,
    page_case_ids: set[str],
) -> EvidenceCandidate | None:
    """Admit status only when two preprocessing families agree and are visible."""
    if page_case_ids != {active_case_id}:
        return None

    parsed: list[tuple[str, str, TextSpan, float | None, str | None]] = []
    for family, _, spans in variants:
        # The page-level gate above is the exact active-case linkage. Targeted
        # variants may damage digits differently, so do not require each OCR
        # family to reproduce the case ID as well as the fee status.
        result = _variant_fee_status(
            spans,
            active_case_id=active_case_id,
            require_variant_case_id=False,
        )
        if result is not None:
            status, status_span, amount, waiver = result
            parsed.append((family, status, status_span, amount, waiver))
    values = {status for _, status, _, _, _ in parsed}
    if len(values) != 1:
        return None
    status = next(iter(values))
    families = {family for family, _, _, _, _ in parsed}
    if len(families) < 2:
        return None

    for _, _, status_span, amount, waiver_code in parsed:
        if _bbox_has_horizontal_strike(png_bytes, status_span.bbox):
            return None
        waiver = re.sub(r"[^A-Z0-9]", "", (waiver_code or "").upper())
        if waiver == "DIPWAIVER" and status != "waived":
            return None
        if amount is not None and amount > 0 and status != "paid":
            return None
        if amount == 0 and status in {"paid", "waived"} and waiver != "DIPWAIVER":
            return None

    supporting_spans = [status_span for _, _, status_span, _, _ in parsed]
    chosen = max(
        supporting_spans,
        key=lambda span: span.confidence or 0.0,
    )
    confidence_values = [
        span.confidence for span in supporting_spans if span.confidence is not None
    ]
    confidence = min(confidence_values) if confidence_values else 0.5
    return EvidenceCandidate(
        field="fee_status",
        raw_value=status,
        normalized_value=status,
        case_id=active_case_id,
        applicant_id=None,
        page_index=chosen.page_index,
        bbox=chosen.bbox,
        document_type="fee_receipt",
        source_type="tesseract",
        trust_tier=85,
        extraction_method="fee_status_dual_preprocess",
        extraction_confidence=float(confidence),
        visible=True,
        supporting_text=(
            f"Dual-preprocess Fee Status -> {status}; "
            f"families={','.join(sorted(families))}"
        ),
        warnings=("ocr_family_agreement", "pixel_strike_checked"),
    )


def extract_fee_receipt_candidates(spans: list[TextSpan]) -> list[EvidenceCandidate]:
    """Extract fee status only within a visible, source-consistent receipt."""
    visible_by_page_source: dict[tuple[int, str], list[TextSpan]] = defaultdict(list)
    for span in spans:
        if span.is_visible:
            visible_by_page_source[(span.page_index, span.source)].append(span)

    candidates: list[EvidenceCandidate] = []
    for (page_index, source), source_spans in visible_by_page_source.items():
        text = _ordered_text(source_spans)
        exact_header = FEE_RECEIPT_RE.search(text) is not None
        fuzzy_header = source == "tesseract" and _has_fuzzy_receipt_header(text)
        if not exact_header and not fuzzy_header:
            continue
        status_match = FEE_STATUS_RE.search(text)
        used_ocr_status_fallback = False
        if status_match is None and fuzzy_header:
            status_match = OCR_FEE_STATUS_RE.search(text)
            used_ocr_status_fallback = status_match is not None
        amount_match = AMOUNT_RE.search(text)
        waiver_match = WAIVER_RE.search(text)
        # Preserve established structured exact-receipt evidence, but never
        # admit a newly recovered degraded/status-only value from a visibly
        # watermarked sample page.
        if SAMPLE_DENIAL_RE.search(text) and (
            not exact_header
            or (
                used_ocr_status_fallback
                and amount_match is None
                and waiver_match is None
            )
        ):
            continue
        displayed = _normalize_ocr_status(
            status_match.group(1) if status_match else None
        )
        amount = _parse_amount(amount_match.group(1) if amount_match else None)
        waiver = waiver_match.group(1) if waiver_match else None
        repeated_case_id = _repeated_case_id(text)
        if (
            not exact_header
            and amount is None
            and waiver is None
            and (
                displayed not in {"paid", "unpaid"}
                or repeated_case_id is None
            )
        ):
            continue
        effective, method = _effective_status(displayed, amount, waiver)
        if effective is None:
            continue

        confidences = [
            span.confidence for span in source_spans if span.confidence is not None
        ]
        mean_confidence = (
            sum(confidences) / len(confidences) if confidences else 0.5
        )
        trust = 90 if source == "native_pdf" else 60
        candidates.append(
            EvidenceCandidate(
                field="fee_status",
                raw_value=status_match.group(1) if status_match else effective,
                normalized_value=effective,
                case_id=repeated_case_id or nb.normalize_case_id(text),
                applicant_id=None,
                page_index=page_index,
                bbox=_merge_bboxes(source_spans),
                document_type="fee_receipt",
                source_type=source,
                trust_tier=trust,
                extraction_method=method,
                extraction_confidence=float(mean_confidence),
                visible=True,
                supporting_text=(
                    f"Fee Status -> {displayed or 'unreadable'}; "
                    f"Amount -> {amount}; Waiver Code -> {waiver or 'unreadable'}"
                ),
            )
        )
    return candidates
