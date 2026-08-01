from __future__ import annotations

import re
from collections import defaultdict

from mib_pipeline.types import EvidenceCandidate, ResolvedField

OUTPUT_FIELDS = (
    "case_id",
    "applicant_name",
    "species_code",
    "home_world",
    "visa_class",
    "sponsor_id",
    "arrival_date",
    "declared_purpose",
    "risk_flags",
    "fee_status",
)

PACKET_FOOTER_RE = re.compile(
    r"^\s*Packet\s+(MIB-\d{6})\s*/\s*page\s+(\d+)\s*$",
    re.IGNORECASE,
)


def _usable(candidate: EvidenceCandidate) -> bool:
    if candidate.normalized_value is None:
        return False
    if candidate.normalized_value == "" and candidate.field != "risk_flags":
        return False
    return True


def _dominant_packet_footer_case_id(
    by_value: dict[str, list[EvidenceCandidate]],
) -> tuple[str, list[int]] | None:
    """Resolve a case ID repeated in page-number-consistent packet footers."""
    footer_pages: dict[str, set[int]] = defaultdict(set)
    for value, group in by_value.items():
        for candidate in group:
            match = PACKET_FOOTER_RE.match(candidate.supporting_text)
            if match is None:
                continue
            footer_value = match.group(1).upper()
            footer_page = int(match.group(2))
            if (
                footer_value == value
                and footer_page == candidate.page_index + 1
                and candidate.extraction_method == "regex_case_id"
            ):
                footer_pages[value].add(candidate.page_index)

    repeated = [
        (value, pages)
        for value, pages in footer_pages.items()
        if len(pages) >= 2
    ]
    if len(repeated) != 1:
        return None
    value, pages = repeated[0]
    return value, sorted(page + 1 for page in pages)


def resolve_field(field: str, candidates: list[EvidenceCandidate]) -> ResolvedField:
    usable = [c for c in candidates if _usable(c)]
    if not usable:
        return ResolvedField(field=field, value=None, chosen=None, status="missing", confidence=0.0)

    visible = [c for c in usable if c.visible and c.trust_tier > 0]
    if not visible:
        return ResolvedField(
            field=field,
            value=None,
            chosen=None,
            alternatives=usable,
            status="untrusted_only",
            confidence=0.05,
            reasons=["only_untrusted_or_hidden_evidence"],
        )

    by_value: dict[str, list[EvidenceCandidate]] = defaultdict(list)
    for candidate in visible:
        assert candidate.normalized_value is not None
        by_value[candidate.normalized_value].append(candidate)

    if field == "case_id" and len(by_value) > 1:
        dominant_footer = _dominant_packet_footer_case_id(by_value)
        if dominant_footer is not None:
            value, pages = dominant_footer
            group = by_value[value]
            best_candidate = max(
                group,
                key=lambda candidate: (
                    candidate.trust_tier,
                    candidate.extraction_confidence,
                ),
            )
            return ResolvedField(
                field=field,
                value=value,
                chosen=best_candidate,
                alternatives=[
                    candidate
                    for candidate in usable
                    if candidate is not best_candidate
                ],
                status="resolved",
                confidence=0.99,
                reasons=[
                    "repeated_page_consistent_packet_footers:"
                    + ",".join(str(page) for page in pages)
                ],
            )

    ranked: list[tuple[str, int, EvidenceCandidate]] = []
    for value, group in by_value.items():
        best = max(group, key=lambda c: (c.trust_tier, c.extraction_confidence))
        ranked.append((value, best.trust_tier, best))
    ranked.sort(key=lambda item: (item[1], item[2].extraction_confidence), reverse=True)

    best_value, best_tier, best_candidate = ranked[0]
    alternatives = [c for c in usable if c is not best_candidate]

    # Conflict when another value has comparable trusted support.
    conflicting = [
        (value, tier, cand)
        for value, tier, cand in ranked[1:]
        if value != best_value and tier >= best_tier - 10 and tier >= 50
    ]
    if conflicting:
        return ResolvedField(
            field=field,
            value=None,
            chosen=best_candidate,
            alternatives=alternatives,
            status="conflicting",
            confidence=0.35,
            reasons=[
                f"competing_values:{best_value}|{'|'.join(sorted(v for v, _, _ in conflicting))}"
            ],
        )

    return ResolvedField(
        field=field,
        value=best_value,
        chosen=best_candidate,
        alternatives=alternatives,
        status="resolved",
        confidence=min(0.99, 0.55 + best_tier / 200.0 + best_candidate.extraction_confidence * 0.2),
        reasons=[f"selected_trust_tier_{best_tier}"],
    )


def resolve_fields(candidates: list[EvidenceCandidate]) -> dict[str, ResolvedField]:
    by_field: dict[str, list[EvidenceCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_field[candidate.field].append(candidate)
    return {field: resolve_field(field, by_field.get(field, [])) for field in OUTPUT_FIELDS}
