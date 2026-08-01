"""Bounded repairs applied to emitted extraction output.

These run after adjudication, so a repair can never change a decision. They
recover values the resolver missed from two stable, corroborating layout
structures: the planetary registry's ``Registry Name`` row and the sponsor
attestation letter's ``class <VISA> compliance`` clause.

Only visible native spans feed the repair text. Hidden or off-crop content is
excluded upstream by :mod:`mib_pipeline.pdf.visibility`, so a planted answer
key cannot supply a repaired value.
"""

from __future__ import annotations

import re

from mib_pipeline.extraction import baseline as nb
from mib_pipeline.extraction.spatial import _normalize_applicant_name
from mib_pipeline.types import TextSpan

NAME_TOKEN = r"[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+"
REGISTRY_NAME_RE = re.compile(rf"Registry\s+Name\s+({NAME_TOKEN})")
APPLICANT_NAME_RE = re.compile(rf"Applicant\s*:?\s+({NAME_TOKEN})")
ATTESTATION_NAME_RE = re.compile(
    rf"attests\s+that\s+({NAME_TOKEN})\s+is\s+expected\s+on\s+Earth",
    re.IGNORECASE,
)
SPONSOR_VISA_RE = re.compile(
    r"responsibility\s+for\s+class\s+([A-Z0-9-]+)\s+compliance",
    re.IGNORECASE,
)

# A repaired visa may never introduce the hard-denial class: the attestation
# clause states the sponsor's obligation, not an adjudicated transit finding.
REPAIRABLE_VISA_EXCLUSIONS = frozenset({"TRANSIT-7"})

UNSET_VALUES = frozenset({"", "unknown", "n/a", "none"})

# Text-layer sources. OCR is excluded: a repair must not promote a noisy
# rendered reading over the value the resolver already weighed.
NATIVE_SOURCES = frozenset({"native_pdf", "liteparse"})


def _clean_person_name(raw: str) -> str | None:
    """Trim a matched name to its first two tokens and reject non-names."""
    text = nb.normalize_ws(raw)
    text = re.split(r"\s{2,}|\s+PASSPORT|\s+CASE|\s+SPN|\s+is\b", text)[0].strip()
    parts = text.split()
    if len(parts) < 2:
        return None
    if not all(re.fullmatch(r"[A-Z][a-z]+", part) for part in parts[:2]):
        return None
    return _normalize_applicant_name(" ".join(parts[:2]))


def _unique(values: list[str]) -> str | None:
    distinct = set(values)
    return values[0] if len(distinct) == 1 else None


def repair_text(spans: list[TextSpan]) -> str:
    """Visible native text, one geometric line per line, page by page.

    Lines stay separate so a greedy name pattern cannot run from one row's
    value into the next row's label.
    """
    by_page: dict[int, list[TextSpan]] = {}
    for span in spans:
        if span.is_visible and span.source in NATIVE_SOURCES:
            by_page.setdefault(span.page_index, []).append(span)
    return "\n".join(
        line
        for page_index in sorted(by_page)
        for line in nb.ordered_lines(by_page[page_index])
    )


def _registry_name(text: str) -> str | None:
    return _unique(
        [
            name
            for raw in REGISTRY_NAME_RE.findall(text)
            if (name := _clean_person_name(raw))
        ]
    )


def _fallback_name(text: str) -> str | None:
    for pattern in (APPLICANT_NAME_RE, ATTESTATION_NAME_RE):
        name = _unique(
            [
                cleaned
                for raw in pattern.findall(text)
                if (cleaned := _clean_person_name(raw))
            ]
        )
        if name is not None:
            return name
    return None


def _sponsor_visa(text: str) -> str | None:
    return _unique(
        [
            normalized
            for raw in SPONSOR_VISA_RE.findall(text)
            if (normalized := nb.normalize_visa_class(raw))
            and normalized not in REPAIRABLE_VISA_EXCLUSIONS
        ]
    )


def repair_emitted_fields(
    values: dict[str, str],
    spans: list[TextSpan],
) -> tuple[dict[str, str], list[str]]:
    """Return emitted values with bounded repairs applied, plus repair names.

    ``applicant_name`` prefers a unique registry row over the resolved value:
    the registry is the authoritative identity record, and the intake form
    carries a deliberate name-swap trap. ``visa_class`` is filled only when it
    is otherwise unset.
    """
    text = repair_text(spans)
    if not text:
        return values, []

    repaired = dict(values)
    applied: list[str] = []

    registry_name = _registry_name(text)
    if registry_name is not None and repaired.get("applicant_name") != registry_name:
        repaired["applicant_name"] = registry_name
        applied.append("applicant_name:registry_row")
    elif str(repaired.get("applicant_name") or "").strip().casefold() in UNSET_VALUES:
        fallback = _fallback_name(text)
        if fallback is not None:
            repaired["applicant_name"] = fallback
            applied.append("applicant_name:visible_fallback")

    if str(repaired.get("visa_class") or "").strip().casefold() in UNSET_VALUES:
        visa = _sponsor_visa(text)
        if visa is not None:
            repaired["visa_class"] = visa
            applied.append("visa_class:sponsor_attestation")

    return repaired, applied
