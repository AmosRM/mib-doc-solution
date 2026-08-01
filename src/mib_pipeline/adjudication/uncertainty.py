"""Packet-level uncertainty checks that can block residual approval."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import re

from rapidfuzz import fuzz

from mib_pipeline.extraction.baseline import (
    CASE_ID_RE,
    normalize_date,
    normalize_sponsor_id,
    normalize_ws,
)
from mib_pipeline.types import PageManifest, ResolvedField, TextSpan

SPONSOR_LETTER_HEADINGS = (
    "Sponsor Attestation Letter",
    "Sponsor Revocation Letter",
)
PACKET_RECEIPT_REFERENCE_DATE = date(2026, 7, 7)
STALE_AFTER_DAYS = 180
PACKET_RECEIPT_RE = re.compile(
    r"\b(?:packet\s+receipt(?:\s+date)?|receipt\s+date|"
    r"packet\s+received(?:\s+on)?)\s*[:#|-]?\s*"
    r"(?P<date>\d{4}[-/]\d{1,2}[-/]\d{1,2})\b",
    re.IGNORECASE,
)
UNREADABLE_VALUE_RE = re.compile(
    r"\b(?P<label>arrival\s+date|fee\s+status|visa\s+class|observed\s+flags?|risk\s+flags?)"
    r"\s*[:#|-]?\s*(?:\[?\s*)"
    r"(?P<marker>unreadable|illegible|cut\s+out|redacted|lost)"
    r"(?:\s*\]?)",
    re.IGNORECASE,
)
UNREADABLE_FIELD_MAP = {
    "arrival date": "arrival_date",
    "fee status": "fee_status",
    "visa class": "visa_class",
    "observed flag": "risk_flags",
    "observed flags": "risk_flags",
    "risk flag": "risk_flags",
    "risk flags": "risk_flags",
}


@dataclass(frozen=True)
class PacketReceiptEvidence:
    value: date
    page_index: int
    source_type: str
    supporting_text: str


def _ordered_text(spans: list[TextSpan]) -> str:
    ordered = sorted(spans, key=lambda span: (span.bbox.y0, span.bbox.x0))
    return normalize_ws(" ".join(span.text for span in ordered))


def _sponsor_heading_similarity(text: str) -> float:
    words = [word for word in text.split() if any(character.isalnum() for character in word)]
    # Document headings occur first. Searching arbitrary later windows creates
    # false matches from damaged registry prose such as "tae Le fs".
    windows = [" ".join(words[:size]) for size in (3, 4) if len(words) >= size]
    return max(
        (
            fuzz.WRatio(window, heading)
            for window in windows
            for heading in SPONSOR_LETTER_HEADINGS
        ),
        default=0.0,
    )


def unresolved_sponsor_letter_pages(
    pages: list[PageManifest],
    native_spans: list[TextSpan],
    ocr_spans: list[TextSpan],
    fields: dict[str, ResolvedField],
) -> list[int]:
    """Return likely sponsor-letter pages whose decisive contents remain unreadable.

    This is deliberately an approval-only uncertainty signal, not denial
    evidence. A damaged page must never teach the system a new revoked sponsor.
    """
    visa = fields.get("visa_class")
    if visa is not None and visa.status == "resolved" and visa.value == "DIP-1":
        return []

    native_by_page: dict[int, list[TextSpan]] = defaultdict(list)
    ocr_by_page: dict[int, list[TextSpan]] = defaultdict(list)
    for span in native_spans:
        if span.is_visible:
            native_by_page[span.page_index].append(span)
    for span in ocr_spans:
        if span.is_visible:
            ocr_by_page[span.page_index].append(span)

    unresolved: list[int] = []
    for page in pages:
        if page.visible_native_char_count >= 80:
            continue
        page_ocr = ocr_by_page.get(page.page_index, [])
        if not 8 <= len(page_ocr) <= 40:
            continue
        text = _ordered_text(page_ocr)
        if _sponsor_heading_similarity(text) < 48:
            continue
        confidences = [
            span.confidence for span in page_ocr if span.confidence is not None
        ]
        mean_confidence = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )
        if mean_confidence >= 0.6:
            continue
        if normalize_sponsor_id(text) is not None:
            continue
        unresolved.append(page.page_index)
    return unresolved


def critical_unreadable_fields(spans: list[TextSpan]) -> list[str]:
    """Find explicit visible unreadable markers for outcome-critical fields."""
    by_page_source: dict[tuple[int, str], list[TextSpan]] = defaultdict(list)
    for span in spans:
        if span.is_visible:
            by_page_source[(span.page_index, span.source)].append(span)

    fields: set[str] = set()
    for source_spans in by_page_source.values():
        # Adapter order preserves native reading order and Tesseract block order,
        # which keeps split labels beside their explicit damage markers.
        text = normalize_ws(" ".join(span.text for span in source_spans))
        for match in UNREADABLE_VALUE_RE.finditer(text):
            label = normalize_ws(match.group("label")).casefold()
            field = UNREADABLE_FIELD_MAP.get(label)
            if field is not None:
                fields.add(field)
    return sorted(fields)


def extract_packet_receipt_date(
    spans: list[TextSpan],
    *,
    active_case_id: str,
) -> PacketReceiptEvidence | None:
    """Extract an exact visible receipt date linked only to the active case."""
    by_page_source: dict[tuple[int, str], list[TextSpan]] = defaultdict(list)
    for span in spans:
        if span.is_visible:
            by_page_source[(span.page_index, span.source)].append(span)

    candidates: list[PacketReceiptEvidence] = []
    for (page_index, source_type), source_spans in by_page_source.items():
        text = normalize_ws(" ".join(span.text for span in source_spans))
        case_ids = {
            f"MIB-{match.group(1)}" for match in CASE_ID_RE.finditer(text)
        }
        if case_ids != {active_case_id}:
            continue
        for match in PACKET_RECEIPT_RE.finditer(text):
            normalized = normalize_date(match.group("date"))
            if normalized is None:
                continue
            try:
                value = date.fromisoformat(normalized)
            except ValueError:
                continue
            candidates.append(
                PacketReceiptEvidence(
                    value=value,
                    page_index=page_index,
                    source_type=source_type,
                    supporting_text=match.group(0),
                )
            )

    distinct = {candidate.value for candidate in candidates}
    if len(distinct) != 1:
        return None
    return max(
        candidates,
        key=lambda candidate: (
            candidate.source_type == "native_pdf",
            -candidate.page_index,
        ),
    )


def _arrival_is_stale(
    fields: dict[str, ResolvedField],
    receipt_evidence: PacketReceiptEvidence | None,
) -> bool:
    """Conservatively block residual approval for apparently stale non-DIP dates.

    The public data snapshot is dated 2026-07-07. Without a separately
    extracted packet-receipt date, a non-diplomatic arrival already more than
    180 days old at that reference point cannot safely be approved.
    """
    visa = fields.get("visa_class")
    arrival = fields.get("arrival_date")
    if (
        visa is None
        or arrival is None
        or visa.status != "resolved"
        or arrival.status != "resolved"
        or visa.value == "DIP-1"
        or not arrival.value
    ):
        return False
    try:
        arrival_date = date.fromisoformat(arrival.value)
    except ValueError:
        return False
    receipt_date = (
        receipt_evidence.value
        if receipt_evidence is not None
        else PACKET_RECEIPT_REFERENCE_DATE
    )
    return arrival_date < receipt_date - timedelta(days=STALE_AFTER_DAYS)


def potentially_stale_arrival(
    fields: dict[str, ResolvedField],
    receipt_evidence: PacketReceiptEvidence | None = None,
) -> bool:
    """Return the approval-only stale-date uncertainty signal."""
    return _arrival_is_stale(fields, receipt_evidence)


def stale_arrival_denial_supported(
    fields: dict[str, ResolvedField],
    receipt_evidence: PacketReceiptEvidence | None = None,
) -> bool:
    """Require native visa and arrival provenance before a hard stale denial."""
    if not _arrival_is_stale(fields, receipt_evidence):
        return False
    visa = fields.get("visa_class")
    arrival = fields.get("arrival_date")
    if visa is None or arrival is None or visa.chosen is None or arrival.chosen is None:
        return False
    return (
        visa.chosen.source_type == "native_pdf"
        and arrival.chosen.source_type == "native_pdf"
        and visa.chosen.trust_tier >= 70
        and arrival.chosen.trust_tier >= 50
    )
