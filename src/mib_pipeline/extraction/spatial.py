"""Spatial label→value pairing for split-label form layouts.

Typical MIB intake/registry/fee pages place labels in a left column and values
on the same line to the right. Values often have a slightly smaller y0 than
their labels, so reading-order "next span" pairing assigns the next row's value
(e.g. Applicant → species code). This module pairs by geometry instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from mib_pipeline.extraction import baseline as nb
from mib_pipeline.types import BoundingBox, EvidenceCandidate, TextSpan

# Fields owned by the spatial resolver. risk_flags stays regex/anchor-led.
SPATIAL_FIELDS = (
    "fee_status",
    "arrival_date",
    "applicant_name",
    "species_code",
    "home_world",
    "declared_purpose",
)

LABEL_ALIASES: dict[str, tuple[str, ...]] = {
    "fee_status": ("fee status", "fee"),
    "arrival_date": ("arrival date", "arrival"),
    "applicant_name": ("applicant name", "applicant"),
    "species_code": ("species code", "species"),
    "home_world": ("home world",),
    "declared_purpose": ("declared purpose", "purpose"),
    "visa_class": ("visa class", "visa"),
    "sponsor_id": ("sponsor id", "sponsor"),
}

# Labels that must never be consumed as values.
ALL_LABEL_TOKENS = {
    "case id",
    "applicant",
    "applicant name",
    "species",
    "species code",
    "home world",
    "visa",
    "visa class",
    "sponsor",
    "sponsor id",
    "arrival",
    "arrival date",
    "declared purpose",
    "purpose",
    "observed flags",
    "risk flags",
    "flags",
    "fee",
    "fee status",
    "amount",
    "waiver code",
    "registry name",
    "registry status",
    "packet receipt",
    "signature",
    "date signed",
    "issue date",
    "birth date",
}

ARRIVAL_NEGATIVE_LABELS = {
    "packet receipt",
    "receipt date",
    "signature",
    "date signed",
    "issue date",
    "birth date",
    "waiver code",
}

SAME_LINE_Y_TOL = 12.0
BELOW_MAX_GAP = 36.0
BELOW_X_ALIGN = 48.0
RIGHT_MIN_GAP = -4.0
RIGHT_MAX_GAP = 320.0
MULTILINE_LABEL_GAP = 14.0


@dataclass(frozen=True)
class LabelHit:
    field: str
    text: str
    page_index: int
    bbox: BoundingBox
    spans: tuple[TextSpan, ...]
    document_type: str
    trust_tier: int


@dataclass
class ValueCandidate:
    field: str
    span: TextSpan
    raw_value: str
    normalized_value: str | None
    relation: str  # right | below | same_span
    score: float
    label: LabelHit
    warnings: tuple[str, ...] = ()


def _norm_label(text: str) -> str:
    return nb.normalize_ws(text).casefold().rstrip(":#-")


def _is_label_text(text: str) -> bool:
    token = _norm_label(text)
    if token in ALL_LABEL_TOKENS:
        return True
    # Bare punctuation / image placeholders are not values.
    if token in {":", "-", "—", "–"}:
        return True
    if "image" in token and len(token) < 40:
        return True
    return False


def _center_y(bbox: BoundingBox) -> float:
    return (bbox.y0 + bbox.y1) / 2.0


def _center_x(bbox: BoundingBox) -> float:
    return (bbox.x0 + bbox.x1) / 2.0


def _merge_bboxes(boxes: list[BoundingBox]) -> BoundingBox:
    return BoundingBox(
        min(b.x0 for b in boxes),
        min(b.y0 for b in boxes),
        max(b.x1 for b in boxes),
        max(b.y1 for b in boxes),
        boxes[0].coordinate_space,
    )


def _known_alias_set() -> set[str]:
    aliases: set[str] = set()
    for values in LABEL_ALIASES.values():
        aliases.update(values)
    return aliases


def _combine_multiline_labels(spans: list[TextSpan]) -> list[tuple[str, list[TextSpan]]]:
    """Yield single-span labels plus adjacent fragments forming a known alias.

    Important: do not glue an entire left-hand form column together. Real packets
    place complete labels ("Applicant", "Species Code") 20–24pt apart; only split
    aliases like "Fee"/"Status" or "Home"/"World" should merge.
    """
    ordered = sorted(spans, key=lambda s: (s.page_index, s.bbox.y0, s.bbox.x0))
    known = _known_alias_set()
    used_in_merge: set[int] = set()
    combined: list[tuple[str, list[TextSpan]]] = []

    # Pass 1: merge adjacent fragments only when their combined text is a
    # complete known alias. A fragment may itself be a shorter alias: for
    # example "Fee" + "Status", "Arrival" + "Date", or "Applicant" +
    # "Name". The exact combined-alias check prevents unrelated form rows from
    # being glued together.
    for idx, span in enumerate(ordered):
        if idx in used_in_merge:
            continue
        partner = None
        partner_idx = None
        for j in range(idx + 1, min(idx + 4, len(ordered))):
            if j in used_in_merge:
                continue
            other = ordered[j]
            if other.page_index != span.page_index:
                break
            if other.source != span.source:
                continue
            merged = _norm_label(f"{span.text} {other.text}")
            horizontal_gap = other.bbox.x0 - span.bbox.x1
            horizontal_max_gap = (
                24.0
                if span.bbox.coordinate_space == "render_pixels"
                else 12.0
            )
            if (
                merged in {"home world", "declared purpose"}
                and abs(_center_y(other.bbox) - _center_y(span.bbox))
                <= SAME_LINE_Y_TOL
                and -3.0 <= horizontal_gap <= horizontal_max_gap
            ):
                partner = other
                partner_idx = j
                break
            gap = other.bbox.y0 - span.bbox.y1
            if gap < -2 or gap > MULTILINE_LABEL_GAP:
                if gap > MULTILINE_LABEL_GAP:
                    break
                continue
            if abs(other.bbox.x0 - span.bbox.x0) > 20:
                continue
            if merged in known:
                partner = other
                partner_idx = j
                break
        if partner is not None and partner_idx is not None:
            used_in_merge.add(idx)
            used_in_merge.add(partner_idx)
            combined.append((f"{span.text} {partner.text}", [span, partner]))

    # Pass 2: every remaining span as its own candidate label text.
    for idx, span in enumerate(ordered):
        if idx in used_in_merge:
            continue
        combined.append((span.text, [span]))
    return combined


def _match_field_for_label(label_text: str) -> str | None:
    token = _norm_label(label_text)
    # Prefer longer aliases first ("fee status" before "fee").
    for field, aliases in LABEL_ALIASES.items():
        for alias in sorted(aliases, key=len, reverse=True):
            if token == alias:
                return field
    return None


def _field_normalizer(field: str):
    return {
        "fee_status": nb.normalize_fee_status,
        "arrival_date": nb.normalize_date,
        "applicant_name": _normalize_applicant_name,
        "species_code": nb.normalize_species,
        "home_world": nb.normalize_home_world,
        "declared_purpose": _normalize_purpose_strict,
        "visa_class": nb.normalize_visa_class,
        "sponsor_id": nb.normalize_sponsor_id,
    }[field]


def _normalize_applicant_name(raw: str) -> str | None:
    value = nb.normalize_ws(raw)
    if not value:
        return None
    if re.search(
        r"\b(?:name\s+cut\s+out|name\s+missing|unreadable|illegible|whiteout)\b",
        value,
        re.IGNORECASE,
    ):
        return None
    if _is_label_text(value):
        return None
    # Reject species / visa / sponsor / case ids leaking into name.
    if nb.normalize_species(value) in nb.KNOWN_SPECIES:
        return None
    if nb.normalize_visa_class(value):
        return None
    if nb.normalize_sponsor_id(value):
        return None
    if nb.normalize_case_id(value):
        return None
    if nb.normalize_fee_status(value) and len(value.split()) == 1:
        return None
    if nb.normalize_date(value):
        return None
    # Reject known home worlds as names.
    if nb.normalize_home_world(value) in nb.KNOWN_HOME_WORLDS and value.casefold() in {
        w.casefold() for w in nb.KNOWN_HOME_WORLDS
    }:
        return None
    # Person-like: at least one letter, not all caps snake species style.
    if not re.search(r"[A-Za-z]", value):
        return None
    if re.fullmatch(r"[A-Z0-9_]{6,}", value) and "_" in value:
        return None
    if value.casefold().startswith("packet "):
        return None
    if value.casefold() in {
        "active",
        "not",
        "not active",
        "inactive",
        "adjacent applicant",
    }:
        return None
    return value


def _is_value_fragment(span: TextSpan, field: str) -> bool:
    value = nb.normalize_ws(span.text)
    pattern = (
        r"[A-Za-z][A-Za-z'’-]{1,24}"
        if field == "applicant_name"
        else r"[A-Za-z0-9][A-Za-z0-9'’.-]{1,30}"
    )
    return bool(re.fullmatch(pattern, value) and not _is_label_text(value))


def _joined_value_spans(
    label: LabelHit,
    spans: list[TextSpan],
) -> list[TextSpan]:
    """Join adjacent OCR value words without merging unrelated form columns."""
    if label.field not in {"applicant_name", "home_world", "declared_purpose"}:
        return []

    fragments: list[TextSpan] = []
    for span in spans:
        if span.page_index != label.page_index or not span.is_visible:
            continue
        if any(span is part for part in label.spans):
            continue
        if not _is_value_fragment(span, label.field):
            continue
        relation = _relation_and_geometry_score(label, span)
        if relation is None or relation[0] != "right":
            # Rendered OCR boxes on a damaged purpose row can be vertically
            # staggered by a few pixels while still visibly overlapping.
            render_purpose_overlap = (
                label.field == "declared_purpose"
                and span.bbox.coordinate_space == "render_pixels"
                and span.bbox.x0 >= label.bbox.x1 - 3.0
                and abs(_center_y(span.bbox) - _center_y(label.bbox)) <= 18.0
            )
            if not render_purpose_overlap:
                continue
        fragments.append(span)

    joined: list[TextSpan] = []
    # Preserve the established adjacent pairing for names/worlds. Purpose OCR
    # boxes need explicit left-to-right pairing because slightly different
    # vertical centers can otherwise reverse "reactor maintenance".
    if label.field == "declared_purpose":
        ordered = sorted(fragments, key=lambda span: (span.source, span.bbox.x0))
        pairs = (
            (first, second)
            for first_index, first in enumerate(ordered)
            for second in ordered[first_index + 1 :]
        )
    else:
        ordered = sorted(
            fragments,
            key=lambda span: (span.source, _center_y(span.bbox), span.bbox.x0),
        )
        pairs = zip(ordered, ordered[1:])
    for first, second in pairs:
        if second.source != first.source:
            continue
        if second.bbox.x0 <= first.bbox.x0:
            continue
        if abs(_center_y(first.bbox) - _center_y(second.bbox)) > SAME_LINE_Y_TOL:
            continue
        gap = second.bbox.x0 - first.bbox.x1
        max_gap = 24.0 if first.bbox.coordinate_space == "render_pixels" else 12.0
        if gap < -3.0 or gap > max_gap:
            continue
        joined_text = f"{first.text} {second.text}"
        if (
            label.field == "home_world"
            and nb.normalize_home_world(joined_text) not in nb.KNOWN_HOME_WORLDS
        ):
            continue
        if (
            label.field == "declared_purpose"
            and _normalize_purpose_strict(joined_text) not in nb.KNOWN_PURPOSES
        ):
            continue
        confidence_values = [
            value
            for value in (first.confidence, second.confidence)
            if value is not None
        ]
        joined.append(
            TextSpan(
                text=joined_text,
                page_index=first.page_index,
                bbox=_merge_bboxes([first.bbox, second.bbox]),
                source=first.source,
                confidence=(
                    sum(confidence_values) / len(confidence_values)
                    if confidence_values
                    else None
                ),
                is_visible=True,
                visibility_reasons=(
                    "joined_applicant_fragments"
                    if label.field == "applicant_name"
                    else f"joined_{label.field}_fragments",
                ),
            )
        )
    return joined


def _normalize_purpose_strict(raw: str) -> str | None:
    raw_clean = nb.normalize_ws(raw).strip(" .,:;|")
    if len(raw_clean) < 3:
        return None
    value = nb.normalize_purpose(raw)
    if not value:
        return None
    if value not in nb.KNOWN_PURPOSES and len(raw_clean.split()) == 2:
        raw_words = raw_clean.casefold().split()
        matches: list[tuple[float, str]] = []
        for purpose in nb.KNOWN_PURPOSES:
            purpose_words = purpose.split()
            if len(purpose_words) != 2:
                continue
            scores = [
                nb.fuzz.ratio(raw_word, purpose_word)
                for raw_word, purpose_word in zip(raw_words, purpose_words)
            ]
            if min(scores) >= 60 and sum(scores) / len(scores) >= 80:
                matches.append((sum(scores), purpose))
        if matches:
            value = max(matches)[1]
    if value not in nb.KNOWN_PURPOSES:
        return None
    if len(value.split()) > 1 and len(raw_clean.split()) < 2:
        return None
    if _is_label_text(value):
        return None
    if value.casefold().startswith("packet "):
        return None
    if nb.normalize_date(value):
        return None
    if nb.normalize_visa_class(value):
        return None
    if nb.normalize_case_id(value):
        return None
    return value


def _grammar_ok(field: str, normalized: str | None, raw: str) -> bool:
    if normalized is None:
        return False
    if _is_label_text(raw):
        return False
    if field == "fee_status":
        return normalized in {"paid", "waived", "unpaid", "unknown"}
    if field == "arrival_date":
        return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", normalized))
    if field == "species_code":
        if not re.fullmatch(r"[A-Z0-9_]{3,40}", normalized):
            return False
        # Do not accept home-world strings coerced into code form.
        if nb.normalize_home_world(raw) in nb.KNOWN_HOME_WORLDS:
            return False
        return True
    if field == "applicant_name":
        return True
    if field == "home_world":
        if normalized not in nb.KNOWN_HOME_WORLDS:
            return False
        # WRatio can map a short component such as "Ze" to "Zeta Reticuli".
        # Multiword worlds require multiword visible evidence.
        if len(normalized.split()) > 1 and len(nb.normalize_ws(raw).split()) < 2:
            return False
        return True
    if field == "declared_purpose":
        return len(normalized) >= 3
    if field == "visa_class":
        return normalized in nb.KNOWN_VISA_CLASSES
    if field == "sponsor_id":
        return nb.normalize_sponsor_id(normalized) == normalized
    return True


def detect_labels(spans: list[TextSpan], page_text: dict[int, str]) -> list[LabelHit]:
    labels: list[LabelHit] = []
    for text, parts in _combine_multiline_labels(spans):
        field = _match_field_for_label(text)
        if field is None:
            continue
        # Avoid treating "purpose" inside long sentences as a form label.
        if len(text.split()) > 4:
            continue
        page_index = parts[0].page_index
        doc_type, doc_tier = nb.guess_document_type(page_text.get(page_index, text))
        # Arrival on non-arrival date labels is filtered later via negative labels.
        if field == "arrival_date" and _norm_label(text) in ARRIVAL_NEGATIVE_LABELS:
            continue
        labels.append(
            LabelHit(
                field=field,
                text=text,
                page_index=page_index,
                bbox=_merge_bboxes([p.bbox for p in parts]),
                spans=tuple(parts),
                document_type=doc_type,
                trust_tier=doc_tier,
            )
        )
    return labels


def _relation_and_geometry_score(label: LabelHit, span: TextSpan) -> tuple[str, float] | None:
    if span.page_index != label.page_index:
        return None
    # Skip spans that are part of the label itself.
    if any(span is part for part in label.spans):
        return None

    ly = _center_y(label.bbox)
    sy = _center_y(span.bbox)
    dx = span.bbox.x0 - label.bbox.x1
    dy = span.bbox.y0 - label.bbox.y1

    # Same line, to the right (primary layout).
    same_line_tolerance = SAME_LINE_Y_TOL
    if (
        label.field == "declared_purpose"
        and "joined_declared_purpose_fragments" in span.visibility_reasons
        and span.bbox.coordinate_space == "render_pixels"
    ):
        same_line_tolerance = 18.0
    if abs(sy - ly) <= same_line_tolerance and RIGHT_MIN_GAP <= dx <= RIGHT_MAX_GAP:
        score = 100.0 - abs(sy - ly) * 3.0 - max(dx, 0.0) * 0.05
        return "right", score

    # Value directly below, column-aligned.
    # Allow a small negative gap: PyMuPDF glyph boxes for stacked lines often
    # overlap by 1–3pt even when the value is visually below the label.
    if -4.0 <= dy <= BELOW_MAX_GAP and abs(span.bbox.x0 - label.bbox.x0) <= BELOW_X_ALIGN:
        # Prefer the nearest non-overlapping / barely-overlapping value.
        score = 70.0 - abs(max(dy, 0.0)) * 1.5 - abs(span.bbox.x0 - label.bbox.x0) * 0.4
        # Strongly prefer values whose top is at/under the label bottom.
        if span.bbox.y0 + 2 >= label.bbox.y0:
            score += 8.0
        return "below", score

    # Same column further right but slightly below (wrapped value).
    if 0 <= (span.bbox.y0 - label.bbox.y0) <= BELOW_MAX_GAP and dx > 20:
        if abs(sy - ly) <= SAME_LINE_Y_TOL * 2:
            score = 60.0 - abs(sy - ly) - dx * 0.05
            return "right", score

    return None


def _source_bonus(span: TextSpan) -> float:
    if not span.is_visible:
        return -40.0
    if span.source == "native_pdf":
        return 12.0
    if span.source == "liteparse":
        return 8.0
    if span.source in {"tesseract", "rapidocr"}:
        return -8.0
    return 0.0


def _doc_bonus(field: str, doc_type: str) -> float:
    if field == "fee_status" and doc_type in {"unclassified", "intake_form"}:
        # Fee receipts often classify as unclassified; still fine.
        return 4.0
    if field in {"applicant_name", "declared_purpose"} and doc_type == "intake_form":
        return 6.0
    if field in {"species_code", "home_world", "arrival_date"} and doc_type in {
        "intake_form",
        "registry_extract",
    }:
        return 4.0
    return 0.0


def generate_value_candidates(
    labels: list[LabelHit],
    spans: list[TextSpan],
) -> list[ValueCandidate]:
    normalizer = {field: _field_normalizer(field) for field in SPATIAL_FIELDS}
    out: list[ValueCandidate] = []

    for label in labels:
        if label.field not in SPATIAL_FIELDS:
            continue
        candidate_spans = spans
        if label.field in {"applicant_name", "home_world", "declared_purpose"}:
            candidate_spans = [
                *spans,
                *_joined_value_spans(label, spans),
            ]
        for span in candidate_spans:
            geom = _relation_and_geometry_score(label, span)
            if geom is None:
                continue
            relation, geom_score = geom
            raw = nb.normalize_ws(span.text)
            if not raw or _is_label_text(raw):
                continue
            # Arrival: reject dates near negative contexts on same line left labels.
            if label.field == "arrival_date":
                nearby_label_text = _norm_label(label.text)
                if any(tok in nearby_label_text for tok in ARRIVAL_NEGATIVE_LABELS):
                    continue

            normalized = normalizer[label.field](raw)
            if not _grammar_ok(label.field, normalized, raw):
                continue

            score = geom_score
            score += _source_bonus(span)
            score += _doc_bonus(label.field, label.document_type)
            score += 5.0 if span.is_visible else -20.0
            score += float(span.confidence or 0.0) * 5.0
            # Prefer intake-form labels slightly over registry for applicant/purpose.
            if label.field in {"applicant_name", "declared_purpose"} and label.document_type == "intake_form":
                score += 8.0
            if label.field == "applicant_name" and len(normalized.split()) == 2:
                score += 12.0
            if (
                label.field == "home_world"
                and normalized in nb.KNOWN_HOME_WORLDS
                and len(raw.split()) == 2
            ):
                score += 12.0
            if (
                label.field == "declared_purpose"
                and normalized in nb.KNOWN_PURPOSES
                and len(raw.split()) == 2
            ):
                score += 12.0
            if label.field == "fee_status" and "fee" in _norm_label(label.text):
                score += 10.0
            if label.field == "arrival_date" and "arrival" in _norm_label(label.text):
                score += 10.0

            out.append(
                ValueCandidate(
                    field=label.field,
                    span=span,
                    raw_value=raw,
                    normalized_value=normalized,
                    relation=relation,
                    score=score,
                    label=label,
                )
            )
    return out


def _span_key(span: TextSpan) -> tuple:
    return (
        span.page_index,
        round(span.bbox.x0, 1),
        round(span.bbox.y0, 1),
        round(span.bbox.x1, 1),
        round(span.bbox.y1, 1),
        span.text,
        span.source,
    )


def assign_exclusive(candidates: list[ValueCandidate]) -> list[ValueCandidate]:
    """Greedy assignment: highest score first; one value span → one field."""
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    used_spans: set[tuple] = set()
    used_label_fields_on_page: set[tuple[int, str, str]] = set()
    chosen: list[ValueCandidate] = []

    for cand in ordered:
        key = _span_key(cand.span)
        if key in used_spans:
            continue
        # One label instance (page+field+label text) keeps its best value only.
        label_key = (cand.label.page_index, cand.field, _norm_label(cand.label.text))
        if label_key in used_label_fields_on_page:
            continue
        used_spans.add(key)
        used_label_fields_on_page.add(label_key)
        chosen.append(cand)
    return chosen


def _to_evidence(cand: ValueCandidate) -> EvidenceCandidate:
    trust = cand.label.trust_tier
    if cand.span.source in {"tesseract", "rapidocr"}:
        trust = max(10, trust - 20)
    if not cand.span.is_visible:
        trust = 0
    # Spatial hits are stronger than reading-order neighbors.
    trust = min(100, trust + 15)
    return EvidenceCandidate(
        field=cand.field,
        raw_value=cand.raw_value,
        normalized_value=cand.normalized_value,
        case_id=None,
        applicant_id=None,
        page_index=cand.span.page_index,
        bbox=cand.span.bbox,
        document_type=cand.label.document_type,
        source_type=cand.span.source,
        trust_tier=trust,
        extraction_method=f"spatial_{cand.relation}",
        extraction_confidence=min(0.99, max(0.2, cand.score / 120.0)),
        visible=cand.span.is_visible,
        supporting_text=f"{cand.label.text} -> {cand.raw_value}",
        warnings=cand.warnings + cand.span.visibility_reasons,
    )


def extract_spatial_candidates(spans: list[TextSpan]) -> list[EvidenceCandidate]:
    """Return spatially paired candidates for SPATIAL_FIELDS, keeping alternatives."""
    if not spans:
        return []

    page_text: dict[int, list[str]] = {}
    for span in spans:
        page_text.setdefault(span.page_index, []).append(span.text)
    page_joined = {idx: " ".join(parts) for idx, parts in page_text.items()}

    labels = detect_labels(spans, page_joined)
    raw_candidates = generate_value_candidates(labels, spans)
    if not raw_candidates:
        return []

    # Prefer native over OCR duplicates of the same normalized value for a field/page.
    deduped: dict[tuple[str, int, str, str], ValueCandidate] = {}
    for cand in raw_candidates:
        assert cand.normalized_value is not None
        # key includes source preference via score; keep best score per field/page/value/relation
        key2 = (cand.field, cand.label.page_index, cand.normalized_value, cand.relation)
        prev = deduped.get(key2)
        if prev is None or cand.score > prev.score:
            deduped[key2] = cand

    exclusive = assign_exclusive(list(deduped.values()))

    # Emit chosen plus strong alternatives (for conflict resolution downstream).
    evidence = [_to_evidence(c) for c in exclusive]

    # Alternatives: other high-scoring candidates for same field not chosen.
    chosen_keys = {(_span_key(c.span), c.field) for c in exclusive}
    claimed_spans = {_span_key(c.span) for c in exclusive}
    for cand in sorted(deduped.values(), key=lambda c: c.score, reverse=True):
        if (_span_key(cand.span), cand.field) in chosen_keys:
            continue
        # Preserve the global one-span→one-field invariant. Without this check,
        # a span assigned to applicant_name could be reintroduced as alternative
        # species_code evidence and create a false downstream conflict.
        if _span_key(cand.span) in claimed_spans:
            continue
        if cand.score < 55:
            continue
        # Keep as alternative evidence with slightly lower trust.
        ev = _to_evidence(cand)
        # Downgrade alternatives so exclusive winners dominate unless comparable.
        evidence.append(
            EvidenceCandidate(
                field=ev.field,
                raw_value=ev.raw_value,
                normalized_value=ev.normalized_value,
                case_id=ev.case_id,
                applicant_id=ev.applicant_id,
                page_index=ev.page_index,
                bbox=ev.bbox,
                document_type=ev.document_type,
                source_type=ev.source_type,
                trust_tier=max(0, ev.trust_tier - 25),
                extraction_method=ev.extraction_method + "_alt",
                extraction_confidence=ev.extraction_confidence * 0.8,
                visible=ev.visible,
                supporting_text=ev.supporting_text,
                warnings=ev.warnings + ("spatial_alternative",),
            )
        )
    return evidence
