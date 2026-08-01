from __future__ import annotations

import re
from datetime import date, datetime

from rapidfuzz import fuzz, process

from mib_pipeline.types import EvidenceCandidate, TextSpan

# Imported lazily in extract_field_candidates to avoid circular import with spatial.

KNOWN_VISA_CLASSES = ("XW-1", "XW-2", "DIP-1", "MED-3", "TRANSIT-7")
KNOWN_SPECIES = (
    "ALPHA_DRACONIAN",
    "ANDROMEDAN",
    "AQUARIAN_MANTIS",
    "ARCTURIAN",
    "CENTAURI_SYNTH",
    "JOVIAN_GASFORM",
    "KAIJU_MICRO",
    "LUNA_SECURID",
    "ORION_GRAYS",
    "SIRIUS_AVIAN",
    "TRIANGULAN",
    "VENUSIAN_MYCELIAL",
)
KNOWN_HOME_WORLDS = (
    "Barnard-c",
    "Eris Relay",
    "Europa Station",
    "Gliese-581g",
    "Kepler-186f",
    "Luyten-b",
    "Mars Dome-7",
    "Proxima-b",
    "Sirius Outpost",
    "Titan Freeport",
    "TRAPPIST-1e",
    "Wolf-1061c",
    "Zeta Reticuli",
)
KNOWN_PURPOSES = (
    "archive audit",
    "cultural exchange",
    "diplomatic",
    "field repair",
    "medical consult",
    "reactor maintenance",
    "research",
    "transit",
    "translation",
    "xenobotany",
)
DISQUALIFYING_FLAGS = (
    "memory_tampering",
    "planetary_embargo",
    "active_warrant",
    "biohazard_red",
)
REVIEW_FLAGS = (
    "identity_conflict",
    "sponsor_mismatch",
    "illegible_biometrics",
    "rescinded_denial",
)
ALL_FLAGS = DISQUALIFYING_FLAGS + REVIEW_FLAGS

CASE_ID_RE = re.compile(r"\bMIB[-\s]?(\d{6})\b", re.IGNORECASE)
SPONSOR_RE = re.compile(r"\bSPN[-\s]?(\d{4})\b", re.IGNORECASE)
VISA_RE = re.compile(r"(?<![A-Z0-9])(XW-?1|XW-?2|DIP-?1|MED-?3|TRANSIT-?7)(?![A-Z0-9])", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(?:(\d{4})[-/](\d{1,2})[-/](\d{1,2})|(\d{1,2})[-/](\d{1,2})[-/](\d{4}))\b"
)
FEE_RE = re.compile(r"\b(paid|waived|unpaid|unknown)\b", re.IGNORECASE)
LABEL_VALUE_RE = re.compile(
    r"(?P<label>"
    r"case\s*id|applicant(?:\s*name)?|species(?:\s*code)?|home\s*world|"
    r"visa(?:\s*class)?|sponsor(?:\s*id)?|arrival(?:\s*date)?|"
    r"declared\s*purpose|purpose|observed\s*flags|risk\s*flags|flags|"
    r"fee(?:\s*status)?"
    r")\s*[:#-]?\s*(?P<value>.+)",
    re.IGNORECASE,
)
MANUAL_APPLICANT_CORRECTION_RE = re.compile(
    r"\bmanual\s+correction:\s*applicant\s+is\s+"
    r"(?P<name>[A-Za-z]+(?:\s+[A-Za-z]+){1,2})\.?",
    re.IGNORECASE,
)
MANUAL_SPONSOR_CORRECTION_RE = re.compile(
    r"\bmanual\s+correction:\s*sponsor\s+is\s+"
    r"(?P<sponsor>SPN[-\s]?\d{4})\b",
    re.IGNORECASE,
)

DOC_TYPE_HINTS = (
    ("adjudicator", 95, ("adjudicator", "manual note", "signed note", "stamp")),
    ("intake_form", 80, ("intake", "application form", "case packet")),
    ("biometric_slip", 70, ("biometric", "observed flags", "biohazard")),
    ("sponsor_attestation", 60, ("sponsor attestation", "sponsor letter")),
    ("registry_extract", 50, ("registry", "civil registry")),
)


def normalize_ws(value: str) -> str:
    return " ".join(value.strip().split())


def ordered_lines(spans: list[TextSpan]) -> list[str]:
    """Group spans into geometric lines, each in left-to-right order.

    PDF internal span order places many form values above their label, so
    callers that match label/value patterns must not rely on it. Callers that
    match a label followed by a bounded value should keep the lines separate:
    joining them lets a greedy value pattern run past the end of its row.
    """
    if not spans:
        return []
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
    return [
        normalize_ws(
            " ".join(
                part.text
                for part in sorted(line_spans, key=lambda item: item.bbox.x0)
            )
        )
        for _, line_spans in lines
    ]


def ordered_text(spans: list[TextSpan]) -> str:
    """Geometric reading order flattened to a single line of text."""
    return normalize_ws(" ".join(ordered_lines(spans)))


def normalize_case_id(raw: str) -> str | None:
    match = CASE_ID_RE.search(raw)
    if not match:
        return None
    return f"MIB-{match.group(1)}"


def normalize_sponsor_id(raw: str) -> str | None:
    match = SPONSOR_RE.search(raw)
    if not match:
        return None
    return f"SPN-{match.group(1)}"


def normalize_visa_class(raw: str) -> str | None:
    compact = re.sub(r"[\s_]+", "", raw.upper())
    match = re.search(r"(XW-?1|XW-?2|DIP-?1|MED-?3|TRANSIT-?7)", compact)
    if not match:
        return None
    token = match.group(1)
    mapping = {
        "XW1": "XW-1",
        "XW-1": "XW-1",
        "XW2": "XW-2",
        "XW-2": "XW-2",
        "DIP1": "DIP-1",
        "DIP-1": "DIP-1",
        "MED3": "MED-3",
        "MED-3": "MED-3",
        "TRANSIT7": "TRANSIT-7",
        "TRANSIT-7": "TRANSIT-7",
    }
    return mapping.get(token)


def normalize_date(raw: str) -> str | None:
    match = DATE_RE.search(raw)
    if not match:
        return None
    try:
        if match.group(1):
            year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        else:
            month, day, year = int(match.group(4)), int(match.group(5)), int(match.group(6))
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_fee_status(raw: str) -> str | None:
    match = FEE_RE.search(raw)
    if not match:
        return None
    return match.group(1).lower()


def normalize_species(raw: str) -> str | None:
    cleaned = normalize_ws(raw).upper().replace(" ", "_").replace("-", "_")
    if cleaned in KNOWN_SPECIES:
        return cleaned
    match = process.extractOne(cleaned, KNOWN_SPECIES, scorer=fuzz.ratio)
    if match and match[1] >= 90:
        return match[0]
    # Preserve unknown non-garbage values rather than forcing a bad match.
    # Reject short fragments like CODE / STATUS that come from split labels.
    if cleaned in {"CODE", "STATUS", "DATE", "NAME", "WORLD", "CLASS", "ID", "FLAGS"}:
        return None
    if re.fullmatch(r"[A-Z0-9_]{6,40}", cleaned) and ("_" in cleaned or len(cleaned) >= 8):
        return cleaned
    return None


def normalize_home_world(raw: str) -> str | None:
    cleaned = normalize_ws(raw)
    if not cleaned:
        return None
    if re.search(r"\b(?:registry\s+lost|missing|unreadable|whiteout)\b", cleaned, re.IGNORECASE):
        return None
    match = process.extractOne(cleaned, KNOWN_HOME_WORLDS, scorer=fuzz.WRatio)
    if match and match[1] >= 90:
        return match[0]
    return cleaned


def normalize_purpose(raw: str) -> str | None:
    cleaned = normalize_ws(raw).rstrip(".;,")
    if not cleaned:
        return None
    match = process.extractOne(cleaned.casefold(), KNOWN_PURPOSES, scorer=fuzz.WRatio)
    if match and match[1] >= 90:
        return match[0]
    return cleaned


def normalize_risk_flags(raw: str) -> str | None:
    text = normalize_ws(raw).casefold().replace("-", "_").replace(" ", "_")
    if text in {"", "none", "null", "n/a", "na", "no_flags", "noflags"}:
        return "none"
    found: list[str] = []
    for flag in ALL_FLAGS:
        if flag in text or flag.replace("_", " ") in raw.casefold():
            found.append(flag)
    # Also accept pipe/comma lists.
    for part in re.split(r"[|,;/]+", raw):
        token = part.strip().casefold().replace(" ", "_").replace("-", "_")
        if token in ALL_FLAGS and token not in found:
            found.append(token)
    if not found:
        return None
    return "|".join(sorted(set(found)))


def guess_document_type(page_text: str) -> tuple[str, int]:
    lowered = page_text.casefold()
    for doc_type, tier, hints in DOC_TYPE_HINTS:
        if any(hint in lowered for hint in hints):
            return doc_type, tier
    return "unclassified", 20


def _trust_for_span(span: TextSpan, doc_tier: int) -> int:
    if not span.is_visible:
        return 0
    if span.source == "tesseract":
        return max(10, doc_tier - 20)
    return doc_tier


def _candidate(
    field: str,
    raw_value: str,
    normalized: str | None,
    span: TextSpan,
    doc_type: str,
    trust_tier: int,
    method: str,
    warnings: tuple[str, ...] = (),
) -> EvidenceCandidate:
    return EvidenceCandidate(
        field=field,
        raw_value=raw_value,
        normalized_value=normalized,
        case_id=None,
        applicant_id=None,
        page_index=span.page_index,
        bbox=span.bbox,
        document_type=doc_type,
        source_type=span.source,
        trust_tier=trust_tier if span.is_visible else 0,
        extraction_method=method,
        extraction_confidence=float(span.confidence or 0.5),
        visible=span.is_visible,
        supporting_text=span.text,
        warnings=warnings + span.visibility_reasons,
    )


def _page_texts(spans: list[TextSpan]) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    for span in spans:
        pages.setdefault(span.page_index, []).append(span.text)
    return {idx: " ".join(parts) for idx, parts in pages.items()}


def extract_field_candidates(spans: list[TextSpan]) -> list[EvidenceCandidate]:
    """Generate provenance-bearing candidates; do not flatten competing values yet."""
    candidates: list[EvidenceCandidate] = []
    page_text = _page_texts(spans)

    # Whole-document regex sweep over each span and page concatenation.
    for span in spans:
        text = span.text
        doc_type, doc_tier = guess_document_type(page_text.get(span.page_index, text))
        trust = _trust_for_span(span, doc_tier)

        manual_applicant = MANUAL_APPLICANT_CORRECTION_RE.search(text)
        if manual_applicant:
            from mib_pipeline.extraction.spatial import _normalize_applicant_name

            raw_name = manual_applicant.group("name").rstrip(".")
            normalized_name = _normalize_applicant_name(raw_name)
            if normalized_name is not None:
                candidates.append(
                    _candidate(
                        "applicant_name",
                        raw_name,
                        normalized_name,
                        span,
                        doc_type,
                        max(110, trust + 15),
                        "manual_applicant_correction",
                    )
                )

        # Exact native correction text is stronger than ordinary sponsor
        # mentions, but it is linked to the active packet before resolution.
        # OCR variants are deliberately excluded from this narrow precedence
        # rule.
        manual_sponsor = MANUAL_SPONSOR_CORRECTION_RE.search(text)
        trusted_manual_sponsor = manual_sponsor if (
            manual_sponsor
            and span.source not in {"tesseract", "rapidocr"}
            and doc_type == "intake_form"
        ) else None
        if trusted_manual_sponsor:
            raw_sponsor = trusted_manual_sponsor.group("sponsor")
            normalized_sponsor = normalize_sponsor_id(raw_sponsor)
            if normalized_sponsor is not None:
                candidates.append(
                    _candidate(
                        "sponsor_id",
                        raw_sponsor,
                        normalized_sponsor,
                        span,
                        doc_type,
                        max(110, trust + 15),
                        "manual_sponsor_correction",
                    )
                )

        for match in CASE_ID_RE.finditer(text):
            raw = match.group(0)
            candidates.append(
                _candidate("case_id", raw, normalize_case_id(raw), span, doc_type, trust, "regex_case_id")
            )
        for match in SPONSOR_RE.finditer(text):
            if (
                trusted_manual_sponsor
                and match.start() == trusted_manual_sponsor.start("sponsor")
                and match.end() == trusted_manual_sponsor.end("sponsor")
            ):
                continue
            raw = match.group(0)
            candidates.append(
                _candidate(
                    "sponsor_id",
                    raw,
                    normalize_sponsor_id(raw),
                    span,
                    doc_type,
                    trust,
                    "regex_sponsor_id",
                )
            )
        for match in VISA_RE.finditer(text.replace(" ", "")):
            raw = match.group(0)
            candidates.append(
                _candidate(
                    "visa_class",
                    raw,
                    normalize_visa_class(raw),
                    span,
                    doc_type,
                    trust,
                    "regex_visa_class",
                )
            )

        label_match = LABEL_VALUE_RE.search(text)
        if label_match:
            from mib_pipeline.extraction.spatial import (
                _normalize_applicant_name,
                _normalize_purpose_strict,
            )

            label = label_match.group("label").casefold()
            value = normalize_ws(label_match.group("value"))
            field_map = {
                "case id": ("case_id", normalize_case_id),
                "applicant": ("applicant_name", _normalize_applicant_name),
                "applicant name": ("applicant_name", _normalize_applicant_name),
                "species": ("species_code", normalize_species),
                "species code": ("species_code", normalize_species),
                "home world": ("home_world", normalize_home_world),
                "visa": ("visa_class", normalize_visa_class),
                "visa class": ("visa_class", normalize_visa_class),
                "sponsor": ("sponsor_id", normalize_sponsor_id),
                "sponsor id": ("sponsor_id", normalize_sponsor_id),
                "arrival": ("arrival_date", normalize_date),
                "arrival date": ("arrival_date", normalize_date),
                "declared purpose": ("declared_purpose", _normalize_purpose_strict),
                "purpose": ("declared_purpose", _normalize_purpose_strict),
                "observed flags": ("risk_flags", normalize_risk_flags),
                "risk flags": ("risk_flags", normalize_risk_flags),
                "flags": ("risk_flags", normalize_risk_flags),
                "fee": ("fee_status", normalize_fee_status),
                "fee status": ("fee_status", normalize_fee_status),
            }
            # Collapse whitespace in label key.
            label_key = normalize_ws(label)
            if label_key in field_map:
                field, normalizer = field_map[label_key]
                normalized = normalizer(value)
                if normalized is not None and not (
                    field == "sponsor_id"
                    and trusted_manual_sponsor is not None
                ):
                    candidate_trust = trust + 5
                    if (
                        field == "applicant_name"
                        and doc_type == "biometric_slip"
                        and "identity_conflict" in page_text.get(span.page_index, "").casefold()
                    ):
                        candidate_trust = max(candidate_trust, 110)
                    candidates.append(
                        _candidate(
                            field,
                            value,
                            normalized,
                            span,
                            doc_type,
                            candidate_trust,
                            "label_value",
                        )
                    )

        fee = normalize_fee_status(text)
        if fee and "fee" in text.casefold():
            candidates.append(_candidate("fee_status", fee, fee, span, doc_type, trust, "regex_fee"))

        flags = normalize_risk_flags(text)
        if flags and any(token in text.casefold() for token in ("flag", "risk", "observed")):
            candidates.append(
                _candidate("risk_flags", flags, flags, span, doc_type, trust, "regex_flags")
            )

        if "arrival" in text.casefold():
            arrival = normalize_date(text)
            if arrival:
                candidates.append(
                    _candidate(
                        "arrival_date",
                        arrival,
                        arrival,
                        span,
                        doc_type,
                        trust,
                        "labeled_date",
                    )
                )

    # Spatial label→value pairing replaces reading-order neighbor pairing for
    # form fields. risk_flags stays regex/anchor-led.
    from mib_pipeline.extraction.spatial import extract_spatial_candidates

    candidates.extend(extract_spatial_candidates(spans))

    # Tesseract emits word-level spans, so the anchor and closed-vocabulary
    # risk value frequently live in separate spans. Recover them only inside a
    # visible biometric-slip context.
    from mib_pipeline.extraction.risk import extract_risk_spatial_candidates

    candidates.extend(extract_risk_spatial_candidates(spans))

    # Fee receipts encode effective status through the visible status, amount,
    # and waiver code together. This also handles word-level OCR and common
    # OCR damage such as "walved".
    from mib_pipeline.extraction.fee import extract_fee_receipt_candidates

    fee_receipt_candidates = extract_fee_receipt_candidates(spans)
    receipt_sources = {
        (candidate.page_index, candidate.source_type)
        for candidate in fee_receipt_candidates
    }
    # A raw status cell may be visibly struck or superseded by amount/waiver
    # evidence. Once a source-consistent receipt candidate exists, discard the
    # lower-level status-only candidate from that same page and source.
    candidates = [
        candidate
        for candidate in candidates
        if not (
            candidate.field == "fee_status"
            and (candidate.page_index, candidate.source_type)
            in receipt_sources
        )
    ]
    candidates.extend(fee_receipt_candidates)

    # Explicit "none" risk flags only when labeled.
    for span in spans:
        if re.search(r"(observed\s*flags|risk\s*flags)\s*[:#-]?\s*none\b", span.text, re.I):
            doc_type, doc_tier = guess_document_type(page_text.get(span.page_index, span.text))
            candidates.append(
                _candidate(
                    "risk_flags",
                    "none",
                    "none",
                    span,
                    doc_type,
                    _trust_for_span(span, doc_tier),
                    "explicit_none_flags",
                )
            )

    return candidates


def parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None
