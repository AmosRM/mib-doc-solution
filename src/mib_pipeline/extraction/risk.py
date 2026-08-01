"""Constrained spatial/page-context extraction for biometric risk flags."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace

from rapidfuzz import fuzz

from mib_pipeline.extraction import baseline as nb
from mib_pipeline.ocr.risk_fusion import RiskOCRReading
from mib_pipeline.ocr.risk_preprocess import assess_original_pixel_visibility
from mib_pipeline.types import BoundingBox, EvidenceCandidate, TextSpan

BIOMETRIC_CONTEXT_RE = re.compile(
    r"(?:FORM[\s._-]*B-?13|Biometric\s+Scan|Species\s+Match|SCAN\s+IMAGE)",
    re.IGNORECASE,
)
OBSERVED_FLAGS_RE = re.compile(
    r"\b(?:(?:[o0dbu][a-z]{4,8}|observed|upserved)\s+"
    r"f(?:[il][a-z]{0,4}|lags?)|(?:risk\s+)?flags?)\s*[:#*-]?\s*",
    re.IGNORECASE,
)
FORM_MARKER_RE = re.compile(
    r"\bform\b.{0,18}\b(?:[b8z2][\s._-]*)?\d{1,2}\b",
    re.IGNORECASE,
)
SCAN_MARKER_RE = re.compile(
    r"\b(?:scan\s+image|[a-z]{3,18}\s+scan\s+s[il]p|scan\s+s[il]p)\b",
    re.IGNORECASE,
)
CASE_LABEL_RE = re.compile(r"\bcase\s+(?:id|[1il]d)\b", re.IGNORECASE)
APPLICANT_LABEL_RE = re.compile(r"\bapplicant\b", re.IGNORECASE)
SPECIES_LABEL_RE = re.compile(
    r"\b[bsp]pecies\s+mat(?:ch|e)\b",
    re.IGNORECASE,
)
FLAG_WINDOW_STOP_RE = re.compile(
    r"\b(?:scan\s+image|packet\s+MIB-|biometric\s+confidence|synthetic\s+hiring)\b",
    re.IGNORECASE,
)
EXPLICIT_NONE_RE = re.compile(r"^(?:none|null|n/?a|no\s+flags?)\b", re.IGNORECASE)
MAX_FLAG_WINDOW_CHARS = 180
FUZZY_FLAG_MIN_SCORE = 64.0
FUZZY_FLAG_MIN_MARGIN = 18.0
FUZZY_OBSERVED_MIN_SCORE = 60.0
FUZZY_FLAGS_MIN_SCORE = 50.0
FUZZY_ANCHOR_MEAN_SCORE = 58.0


def _ordered(spans: list[TextSpan]) -> list[TextSpan]:
    return sorted(spans, key=lambda span: (span.bbox.y0, span.bbox.x0))


def _ordered_text(spans: list[TextSpan]) -> str:
    """Reconstruct lines without allowing far-right OCR noise to split anchors."""
    if not spans:
        return ""
    tolerance = 10.0 if spans[0].bbox.coordinate_space == "render_pixels" else 4.0
    lines: list[tuple[float, list[TextSpan]]] = []
    for span in sorted(spans, key=lambda item: ((item.bbox.y0 + item.bbox.y1) / 2, item.bbox.x0)):
        center_y = (span.bbox.y0 + span.bbox.y1) / 2
        if lines and abs(center_y - lines[-1][0]) <= tolerance:
            previous_y, parts = lines[-1]
            parts.append(span)
            lines[-1] = ((previous_y * (len(parts) - 1) + center_y) / len(parts), parts)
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


def _window_after_anchor(text: str) -> str | None:
    anchor = OBSERVED_FLAGS_RE.search(text)
    anchor_end = anchor.end() if anchor is not None else _fuzzy_anchor_end(text)
    if anchor_end is None:
        return None
    window = text[anchor_end : anchor_end + MAX_FLAG_WINDOW_CHARS]
    stop = FLAG_WINDOW_STOP_RE.search(window)
    if stop is not None:
        window = window[: stop.start()]
    return nb.normalize_ws(window)


def _fuzzy_anchor_end(text: str) -> int | None:
    """Find a damaged two-word anchor, but leave its value matching constrained."""
    words = list(re.finditer(r"[A-Za-z0-9]+", text))
    for observed, flags in zip(words, words[1:]):
        # The two anchor words must still be neighbors; do not bridge layout
        # columns or unrelated prose.
        if flags.start() - observed.end() > 6:
            continue
        observed_score = fuzz.ratio(observed.group().casefold(), "observed")
        flags_score = fuzz.ratio(flags.group().casefold(), "flags")
        if (
            observed_score >= FUZZY_OBSERVED_MIN_SCORE
            and flags_score >= FUZZY_FLAGS_MIN_SCORE
            and (observed_score + flags_score) / 2 >= FUZZY_ANCHOR_MEAN_SCORE
        ):
            return flags.end()
    return None


def _has_biometric_context(text: str) -> bool:
    """Require several independent form markers when the header is damaged."""
    if BIOMETRIC_CONTEXT_RE.search(text):
        return True
    markers = (
        FORM_MARKER_RE.search(text),
        SCAN_MARKER_RE.search(text),
        CASE_LABEL_RE.search(text),
        APPLICANT_LABEL_RE.search(text),
        SPECIES_LABEL_RE.search(text),
    )
    return sum(marker is not None for marker in markers) >= 3


def biometric_context_pages(spans: list[TextSpan]) -> list[int]:
    """Return pages with source-consistent biometric form context."""
    visible_by_page_source: dict[tuple[int, str], list[TextSpan]] = defaultdict(list)
    for span in spans:
        if span.is_visible:
            visible_by_page_source[(span.page_index, span.source)].append(span)
    return sorted(
        {
            page_index
            for (page_index, _), source_spans in visible_by_page_source.items()
            if _has_biometric_context(_ordered_text(source_spans))
        }
    )


def visible_case_ids_on_page(
    spans: list[TextSpan],
    *,
    page_index: int,
) -> set[str]:
    """Collect exact visible case IDs without consulting packet metadata."""
    return {
        normalized
        for span in spans
        if span.is_visible and span.page_index == page_index
        for match in nb.CASE_ID_RE.finditer(span.text)
        if (normalized := nb.normalize_case_id(match.group(0))) is not None
    }


def _compact(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _fuzzy_risk_flags(window: str) -> str | None:
    """Recover uniquely close OCR tokens only inside trusted biometric context."""
    tokens = re.findall(r"[A-Za-z0-9_]+", window)
    matches: set[str] = set()
    for start in range(len(tokens)):
        for width in range(1, min(3, len(tokens) - start) + 1):
            candidate = _compact(" ".join(tokens[start : start + width]))
            if len(candidate) < 7:
                continue
            scored = sorted(
                (
                    fuzz.ratio(candidate, _compact(flag)),
                    flag,
                )
                for flag in nb.ALL_FLAGS
                if 0.6 <= len(candidate) / len(_compact(flag)) <= 1.4
            )
            if not scored:
                continue
            best_score, best_flag = scored[-1]
            runner_up = scored[-2][0] if len(scored) > 1 else 0.0
            if (
                best_score >= FUZZY_FLAG_MIN_SCORE
                and best_score - runner_up >= FUZZY_FLAG_MIN_MARGIN
            ):
                matches.add(best_flag)
    if not matches:
        return None
    return "|".join(sorted(matches))


def extract_agreed_risk_candidate(
    variants: list[tuple[str, str, list[TextSpan]]],
    *,
    active_case_id: str,
    page_case_ids: set[str],
) -> EvidenceCandidate | None:
    """Admit one risk value only when two preprocessing families agree."""
    if page_case_ids != {active_case_id}:
        return None

    by_family: dict[str, list[EvidenceCandidate]] = defaultdict(list)
    observed_values: set[str] = set()
    for family, _, variant_spans in variants:
        for candidate in extract_risk_spatial_candidates(variant_spans):
            if (
                candidate.case_id is not None
                and candidate.case_id != active_case_id
            ):
                return None
            if candidate.normalized_value is not None:
                by_family[family].append(candidate)
                observed_values.add(candidate.normalized_value)

    if len(observed_values) != 1:
        return None
    value = next(iter(observed_values))
    agreeing_families = {
        family
        for family, candidates in by_family.items()
        if any(candidate.normalized_value == value for candidate in candidates)
    }
    if len(agreeing_families) < 2:
        return None

    supporting = [
        candidate
        for candidates in by_family.values()
        for candidate in candidates
        if candidate.normalized_value == value
    ]
    chosen = max(
        supporting,
        key=lambda candidate: candidate.extraction_confidence,
    )
    return replace(
        chosen,
        case_id=active_case_id,
        trust_tier=max(85, chosen.trust_tier),
        extraction_method="biometric_flag_dual_preprocess",
        extraction_confidence=min(
            candidate.extraction_confidence for candidate in supporting
        ),
        supporting_text=(
            f"Dual-preprocess Observed flags -> {value}; "
            f"families={','.join(sorted(agreeing_families))}"
        ),
        warnings=chosen.warnings + ("ocr_family_agreement",),
    )


def extract_risk_spatial_candidates(spans: list[TextSpan]) -> list[EvidenceCandidate]:
    """Extract only closed-vocabulary flags adjacent to a biometric flag anchor."""
    visible_by_page_source: dict[tuple[int, str], list[TextSpan]] = defaultdict(list)
    for span in spans:
        if not span.is_visible:
            continue
        visible_by_page_source[(span.page_index, span.source)].append(span)

    candidates: list[EvidenceCandidate] = []
    for (page_index, source), source_spans in visible_by_page_source.items():
        ordered = _ordered(source_spans)
        source_text = _ordered_text(source_spans)
        page_text = nb.normalize_ws(
            " ".join(
                _ordered_text(group)
                for (candidate_page, _), group in visible_by_page_source.items()
                if candidate_page == page_index
            )
        )
        if not _has_biometric_context(source_text):
            # Do not combine a native header with an unrelated OCR flag. OCR of
            # an image-only biometric slip should recover its own header.
            continue
        window = _window_after_anchor(source_text)
        if window is None:
            continue

        normalized = nb.normalize_risk_flags(window)
        fuzzy = None if normalized == "none" else _fuzzy_risk_flags(window)
        if normalized and fuzzy:
            normalized = "|".join(
                sorted(set(normalized.split("|")) | set(fuzzy.split("|")))
            )
        elif normalized is None:
            normalized = fuzzy
        if normalized is None and EXPLICIT_NONE_RE.search(window):
            normalized = "none"
        if normalized is None:
            continue

        doc_type, doc_tier = nb.guess_document_type(page_text)
        trust = doc_tier
        if source in {"tesseract", "rapidocr"}:
            trust = max(10, trust - 10)
        trust = min(100, trust + 10)
        confidence_values = [
            span.confidence for span in ordered if span.confidence is not None
        ]
        mean_confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else 0.5
        )
        candidates.append(
            EvidenceCandidate(
                field="risk_flags",
                raw_value=window,
                normalized_value=normalized,
                case_id=nb.normalize_case_id(page_text),
                applicant_id=None,
                page_index=page_index,
                bbox=_merge_bboxes(ordered),
                document_type=doc_type,
                source_type=source,
                trust_tier=trust,
                extraction_method="biometric_flag_window",
                extraction_confidence=float(mean_confidence),
                visible=True,
                supporting_text=f"Observed flags -> {window}",
            )
        )

    return candidates


def _anchor_spans(source_spans: list[TextSpan]) -> tuple[list[TextSpan], str]:
    ordered = _ordered(source_spans)
    for span in ordered:
        if OBSERVED_FLAGS_RE.search(span.text):
            return [span], "exact"
    for left, right in zip(ordered, ordered[1:]):
        if abs(left.bbox.y0 - right.bbox.y0) > (12.0 if left.bbox.coordinate_space == "render_pixels" else 5.0):
            continue
        observed_score = fuzz.ratio(left.text.casefold(), "observed")
        flags_score = fuzz.ratio(right.text.casefold(), "flags")
        if observed_score >= FUZZY_OBSERVED_MIN_SCORE and flags_score >= FUZZY_FLAGS_MIN_SCORE:
            return [left, right], "fuzzy"
    # OCR frequently splits a damaged ``Observed`` token across one short
    # span and a second span ending in ``flags``.  Keep the exact support boxes
    # for both pieces rather than falling back to a page-wide candidate box.
    for index, span in enumerate(ordered):
        flags_score = fuzz.partial_ratio(span.text.casefold(), "flags")
        if flags_score < FUZZY_FLAGS_MIN_SCORE:
            continue
        for previous_count in (1, 2):
            start = index - previous_count
            if start < 0:
                continue
            previous = ordered[start:index]
            if all(
                abs(item.bbox.y0 - span.bbox.y0)
                <= (12.0 if item.bbox.coordinate_space == "render_pixels" else 5.0)
                for item in previous
            ):
                return previous + [span], "fuzzy"
    return [], "none"


def extract_risk_ocr_readings(
    spans: list[TextSpan],
    *,
    original_image=None,
    min_tonal_spread: int = 20,
    min_ink_fraction: float = 0.05,
) -> list[RiskOCRReading]:
    """Expose exact anchor/value boxes for the new fusion and visibility gate."""
    visible_by_page_source: dict[tuple[int, str], list[TextSpan]] = defaultdict(list)
    for span in spans:
        if span.is_visible:
            visible_by_page_source[(span.page_index, span.source)].append(span)
    page_case_ids: dict[int, set[str]] = defaultdict(set)
    for span in spans:
        if span.is_visible:
            page_case_ids[span.page_index].update(
                match.group(0).upper().replace(" ", "-")
                for match in nb.CASE_ID_RE.finditer(span.text)
            )
    result: list[RiskOCRReading] = []
    for (page_index, source), source_spans in sorted(visible_by_page_source.items()):
        candidates = extract_risk_spatial_candidates(source_spans)
        if not candidates:
            continue
        anchors, anchor_quality = _anchor_spans(source_spans)
        if not anchors:
            continue
        ordered = _ordered(source_spans)
        anchor_indexes = [ordered.index(anchor) for anchor in anchors]
        after = ordered[max(anchor_indexes) + 1 :]
        anchor_left = min(anchor.bbox.x0 for anchor in anchors)
        anchor_top = min(anchor.bbox.y0 for anchor in anchors)
        anchor_bottom = max(anchor.bbox.y1 for anchor in anchors)
        for candidate in candidates:
            normalized = candidate.normalized_value
            if normalized is None:
                continue
            target_parts = [part for part in normalized.split("|") if part != "none"]
            value_spans = [
                span
                for span in ordered
                if (
                    span not in anchors
                    and span.bbox.y0 <= anchor_bottom + 180
                    and span.bbox.y1 >= anchor_top - 20
                    and span.bbox.x0 >= anchor_left - 10
                    and (
                        normalized == "none"
                        and re.search(r"\bnone\b", span.text, re.IGNORECASE)
                        or normalized != "none"
                        and any(
                            _compact(span.text).find(_compact(part)) >= 0
                            or _compact(part).find(_compact(span.text)) >= 0
                            for part in target_parts
                        )
                    )
                )
            ]
            if not value_spans:
                continue
            visibility = True
            rejection_reasons: tuple[str, ...] = ()
            if original_image is not None:
                checks = assess_original_pixel_visibility(
                    original_image,
                    [span.bbox for span in anchors + value_spans],
                    min_tonal_spread=min_tonal_spread,
                    min_ink_fraction=min_ink_fraction,
                )
                visibility = all(check.accepted for check in checks)
                rejection_reasons = tuple(
                    check.rejection_reason or ""
                    for check in checks
                    if check.rejection_reason
                )
            result.append(
                RiskOCRReading(
                    normalized_value=normalized,
                    explicit_none=normalized == "none",
                    engine=source,
                    family=next(
                        (
                            reason.split(":", 1)[1]
                            for reason in source_spans[0].visibility_reasons
                            if reason.startswith("ocr_variant:")
                        ),
                        source,
                    ),
                    variant=next(
                        (
                            reason.split(":", 1)[1]
                            for reason in source_spans[0].visibility_reasons
                            if reason.startswith("ocr_variant:")
                        ),
                        source,
                    ),
                    page_index=page_index,
                    case_ids_on_page=frozenset(page_case_ids.get(page_index, set())),
                    context_quality="strong",
                    anchor_quality=anchor_quality,
                    mean_confidence=candidate.extraction_confidence,
                    supporting_text=candidate.supporting_text,
                    bbox=candidate.bbox,
                    anchor_bboxes=tuple(span.bbox for span in anchors),
                    value_bboxes=tuple(span.bbox for span in value_spans),
                    original_pixel_visibility=visibility,
                    rejection_reasons=rejection_reasons,
                )
            )
    return result
