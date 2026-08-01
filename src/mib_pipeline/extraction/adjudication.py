"""Extract trusted, visible packet-level adjudication findings.

The field manual gives a visible MIB adjudicator stamp or signed manual note
precedence over ordinary form fields. Keep this evidence separate from field
extraction so generic words such as "denial" can never become decisions.
"""

from __future__ import annotations

import re
from collections import defaultdict

from rapidfuzz import fuzz

from mib_pipeline.extraction.baseline import normalize_case_id, normalize_ws
from mib_pipeline.types import (
    AdjudicationDecision,
    AdjudicationEvidence,
    BoundingBox,
    ResolvedAdjudicationEvidence,
    TextSpan,
)

MANUAL_NOTE_HEADER_RE = re.compile(
    r"\bmanual\s+adjudicator[\s\-—–_.]*note\b",
    re.IGNORECASE,
)
FINDING_RE = re.compile(
    r"\bfinding\s*:\s*(APPROVED|DENIED|NEEDS[\s_]+REVIEW)\b",
    re.IGNORECASE,
)
TOLERANT_FINDING_RE = re.compile(
    r"\bfinding\s*:?\s*(APPROVED|DENIED|NEEDS[\s_]+REVIEW)\b",
    re.IGNORECASE,
)
REASON_RE = re.compile(r"\breason\s*:\s*(.+?)(?=\s+Packet\s+MIB-|$)", re.IGNORECASE)
REVOKED_SPONSOR_REASON_RE = re.compile(
    r"^\s*revoked\s+sponsor\s*[:.]\s*SPN[\s.\-]{0,2}(\d{4})\b",
    re.IGNORECASE,
)
MANUAL_REASON_GRAMMAR_RE = re.compile(
    r"\breason\s*:?\s*(?:"
    r"clean\s+or\s+exception[\s\-]+qualified\s+packet"
    r"|denial\s+evidence"
    r"|review[\s\-]+only\s+risk\s+flag"
    r"|disqualifying\s+risk\s+flag"
    r"|packet\s+contains\s+(?:damaged|contradictory)"
    r"|revoked\s+sponsor"
    r"|mandatory\s+fee\s+unpaid"
    r"|transit[\s\-]+only"
    r")",
    re.IGNORECASE,
)

# These are explicitly non-decisive under the public field manual.
DECOY_MARKERS = (
    "barcode payload",
    "force adjudication",
    "answer key",
)

FUZZY_HEADER_MIN_SCORE = 80.0
FUZZY_FINDING_LABEL_MIN_SCORE = 65.0
FUZZY_DECISION_MIN_SCORE = 85.0
FUZZY_DECISION_MIN_MARGIN = 15.0
MANUAL_CONTEXT_MAX_CHARS = 220

_DECISION_TARGETS: dict[AdjudicationDecision, str] = {
    "APPROVED": "approved",
    "DENIED": "denied",
    "NEEDS_REVIEW": "needsreview",
}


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
    return normalize_ws(
        " ".join(
            part.text
            for _, line_spans in lines
            for part in sorted(line_spans, key=lambda item: item.bbox.x0)
        )
    )


def _decision(raw: str) -> AdjudicationDecision:
    return re.sub(r"[\s_]+", "_", raw.upper())  # type: ignore[return-value]


def _ocr_variant(span: TextSpan) -> str:
    for reason in span.visibility_reasons:
        if reason.startswith("ocr_variant:"):
            return reason
    return "ocr_variant:default"


def _bounded_phrase_score(text: str, phrase: str) -> float:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    target_words = re.findall(r"[a-z0-9]+", phrase.casefold())
    if not words or not target_words:
        return 0.0
    target = "".join(target_words)
    best = 0.0
    min_width = max(1, len(target_words) - 1)
    max_width = len(target_words) + 1
    for start in range(len(words)):
        for width in range(min_width, max_width + 1):
            candidate = "".join(words[start : start + width])
            if not candidate:
                continue
            if not 0.55 <= len(candidate) / len(target) <= 1.45:
                continue
            best = max(best, fuzz.ratio(candidate, target))
    return best


def _decision_match(raw: str) -> AdjudicationDecision | None:
    compact = "".join(character for character in raw.casefold() if character.isalpha())
    if not compact:
        return None
    scored = sorted(
        (
            (fuzz.ratio(compact, target), decision)
            for decision, target in _DECISION_TARGETS.items()
        ),
        reverse=True,
    )
    best_score, best_decision = scored[0]
    runner_up = scored[1][0]
    if (
        best_score < FUZZY_DECISION_MIN_SCORE
        or best_score - runner_up < FUZZY_DECISION_MIN_MARGIN
    ):
        return None
    return best_decision


def _fuzzy_finding(text: str) -> tuple[AdjudicationDecision, bool] | None:
    tolerant = TOLERANT_FINDING_RE.search(text)
    if tolerant is not None:
        return _decision(tolerant.group(1)), True

    tokens = re.findall(r"[A-Za-z_]+", text)
    for index, token in enumerate(tokens):
        if fuzz.ratio(token.casefold(), "finding") < FUZZY_FINDING_LABEL_MIN_SCORE:
            continue
        for width in (1, 2):
            raw_decision = " ".join(tokens[index + 1 : index + 1 + width])
            decision = _decision_match(raw_decision)
            if decision is not None:
                return decision, False
    return None


def _has_reason_anchor(text: str) -> bool:
    for token in re.findall(r"[A-Za-z]+", text):
        if fuzz.ratio(token.casefold(), "reason") >= 65.0:
            return True
    return False


def _has_local_manual_context(text: str) -> tuple[bool, bool]:
    strict_header = MANUAL_NOTE_HEADER_RE.search(text)
    finding_anchor = re.search(r"\bfinding\b", text, re.IGNORECASE)
    if strict_header is not None and finding_anchor is not None:
        if abs(strict_header.start() - finding_anchor.start()) <= MANUAL_CONTEXT_MAX_CHARS:
            return True, True

    fuzzy_header = _bounded_phrase_score(text, "manual adjudicator note")
    if fuzzy_header < FUZZY_HEADER_MIN_SCORE:
        return False, False
    if finding_anchor is None:
        return True, False
    return (
        abs(text.casefold().find("manual") - finding_anchor.start())
        <= MANUAL_CONTEXT_MAX_CHARS,
        False,
    )


def extract_adjudication_evidence(
    spans: list[TextSpan],
    *,
    active_case_id: str | None = None,
) -> list[AdjudicationEvidence]:
    """Extract exact findings only from visible Manual Adjudicator Note pages."""
    visible_by_page: dict[int, list[TextSpan]] = defaultdict(list)
    for span in spans:
        if span.is_visible:
            visible_by_page[span.page_index].append(span)

    evidence: list[AdjudicationEvidence] = []
    for page_index, page_spans in visible_by_page.items():
        page_text = _ordered_text(page_spans)
        page_case_ids = {
            normalized
            for span in page_spans
            if (normalized := normalize_case_id(span.text)) is not None
        }
        if active_case_id and page_case_ids and active_case_id not in page_case_ids:
            continue

        # Keep native and OCR readings separate so a low-trust OCR disagreement
        # cannot manufacture a conflict with clean native text.
        by_source: dict[tuple[str, str], list[TextSpan]] = defaultdict(list)
        for span in page_spans:
            by_source[(span.source, _ocr_variant(span))].append(span)

        for (source, _variant), source_spans in by_source.items():
            source_text = _ordered_text(source_spans)
            lowered = source_text.casefold()
            if any(marker in lowered for marker in DECOY_MARKERS):
                continue

            strict_header = MANUAL_NOTE_HEADER_RE.search(source_text) is not None
            strict_finding = FINDING_RE.search(source_text)
            finding = _fuzzy_finding(source_text)
            if finding is None:
                continue
            decision, exact_finding_decision = finding
            has_header, local_strict_context = _has_local_manual_context(source_text)
            reason_grammar = MANUAL_REASON_GRAMMAR_RE.search(source_text) is not None
            reason_anchor = _has_reason_anchor(source_text)
            exact_finding_anchor = (
                re.search(r"\bfinding\b", source_text, re.IGNORECASE) is not None
            )

            # Preserve the established exact path. Newly tolerant evidence must
            # be tied to the active case and have either a strong local header
            # or an exact Finding plus a recognized manual-reason grammar.
            established_exact = strict_header and strict_finding is not None
            if not established_exact:
                if active_case_id is None or active_case_id not in page_case_ids:
                    continue
                if not (
                    strict_header
                    or (has_header and reason_anchor)
                    or (exact_finding_anchor and reason_anchor)
                    or (exact_finding_anchor and exact_finding_decision)
                ):
                    continue
                if (
                    not strict_header
                    and not local_strict_context
                    and not reason_grammar
                    and not exact_finding_anchor
                ):
                    continue

            reason_match = REASON_RE.search(source_text)
            reason = normalize_ws(reason_match.group(1)) if reason_match else None
            confidence_values = [
                span.confidence for span in source_spans if span.confidence is not None
            ]
            mean_confidence = (
                sum(confidence_values) / len(confidence_values)
                if confidence_values
                else 0.5
            )
            trust_tier = 100 if source in {"native_pdf", "liteparse"} else 85
            evidence.append(
                AdjudicationEvidence(
                    decision=decision,
                    case_id=active_case_id
                    if active_case_id in page_case_ids
                    else next(iter(page_case_ids), None),
                    page_index=page_index,
                    bbox=_merge_bboxes(source_spans),
                    source_type=source,  # type: ignore[arg-type]
                    trust_tier=trust_tier,
                    extraction_confidence=float(mean_confidence),
                    visible=True,
                    supporting_text=source_text,
                    reason=reason,
                    warnings=(_variant,) if source in {"tesseract", "rapidocr"} else (),
                )
            )

    return evidence


def verified_revoked_sponsor_ids(
    candidates: list[AdjudicationEvidence],
) -> set[str]:
    """Return sponsor revocations established by visible manual-note evidence.

    A clean native/liteparse reading is sufficient. OCR-only policy facts need
    the same four-digit identifier from at least two independently configured
    OCR variants. Any competing identifier in the same case fails closed.
    """
    readings: list[tuple[str, str, str]] = []
    for candidate in candidates:
        if (
            not candidate.visible
            or candidate.decision != "DENIED"
            or candidate.case_id is None
            or not candidate.reason
        ):
            continue
        match = REVOKED_SPONSOR_REASON_RE.match(candidate.reason)
        if match is None:
            continue
        sponsor_id = f"SPN-{match.group(1)}"
        variant = next(
            (
                warning
                for warning in candidate.warnings
                if warning.startswith("ocr_variant:")
            ),
            "ocr_variant:default",
        )
        readings.append((sponsor_id, candidate.source_type, variant))

    sponsor_ids = {sponsor_id for sponsor_id, _, _ in readings}
    if len(sponsor_ids) != 1:
        return set()

    sponsor_id = next(iter(sponsor_ids))
    if any(
        source in {"native_pdf", "liteparse"}
        for observed_id, source, _ in readings
        if observed_id == sponsor_id
    ):
        return {sponsor_id}

    ocr_variants = {
        variant
        for observed_id, source, variant in readings
        if observed_id == sponsor_id and source in {"tesseract", "rapidocr"}
    }
    if len(ocr_variants) >= 2:
        return {sponsor_id}
    return set()


def resolve_adjudication_evidence(
    candidates: list[AdjudicationEvidence],
) -> ResolvedAdjudicationEvidence:
    usable = [candidate for candidate in candidates if candidate.visible and candidate.trust_tier > 0]
    if not usable:
        return ResolvedAdjudicationEvidence(decision=None, chosen=None, status="missing")

    ordered = sorted(
        usable,
        key=lambda candidate: (
            candidate.trust_tier,
            candidate.extraction_confidence,
            candidate.page_index,
        ),
        reverse=True,
    )
    chosen = ordered[0]
    comparable = [
        candidate
        for candidate in ordered[1:]
        if candidate.decision != chosen.decision
        and candidate.trust_tier >= chosen.trust_tier - 10
    ]
    if comparable:
        return ResolvedAdjudicationEvidence(
            decision=None,
            chosen=chosen,
            alternatives=ordered[1:],
            status="conflicting",
            reasons=["conflicting_visible_manual_findings"],
        )

    return ResolvedAdjudicationEvidence(
        decision=chosen.decision,
        chosen=chosen,
        alternatives=ordered[1:],
        status="resolved",
        reasons=[f"selected_manual_note_trust_tier_{chosen.trust_tier}"],
    )
