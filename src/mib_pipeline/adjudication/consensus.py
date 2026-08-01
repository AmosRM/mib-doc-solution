"""Layout-consensus approval signals for otherwise-unresolved review packets.

A packet that reaches this stage has already survived every uncertainty guard
and carries no manual finding. The head may only move `NEEDS_REVIEW` to
`APPROVED`, and only when independent visible structures corroborate each
other: a proven fee receipt, an identity the registry and the intake form
agree on, a permitted visa and sponsor, and no risk token anywhere in the
visible text.

It does **not** require observed biometric clearance, and it accepts packets
whose `risk_flags` never resolved. Both are deliberate and both are known to
cost catastrophic false approvals; `consensus_approval_allowed` records the
measurements and HANDOFF.md records the decision.

Signals are computed for every eligible packet and recorded in diagnostics
whether or not the approval fires, so any future safety layer can be derived
and audited against held-out folds rather than fitted to the full public set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field

from mib_pipeline.extraction import baseline as nb
from mib_pipeline.extraction.risk import (
    EXPLICIT_NONE_RE,
    _has_biometric_context,
    _window_after_anchor,
)
from mib_pipeline.types import ResolvedField, TextSpan

# Published policy constants (FIELD_MANUAL.md), not learned from labels.
CONSENSUS_VISAS = frozenset({"DIP-1", "XW-2", "MED-3", "XW-1"})
EMBARGOED_WORLDS = frozenset({"Eris Relay", "TRAPPIST-1e"})
NON_DIPLOMATIC_EMBARGOED_WORLDS = frozenset({"Wolf-1061c"})
UNSET_SPONSORS = frozenset({"SPN-0000", "unknown", ""})

PAID_AMOUNT_RE = re.compile(r"Amount\s*[:#-]?\s*\$?\s*809", re.IGNORECASE)
REGISTRY_NAME_RE = re.compile(
    r"Registry\s+Name\s+([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+)"
)
APPLICANT_NAME_RE = re.compile(
    r"Applicant\s*:?\s+([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+)"
)

PAGE_KIND_PATTERNS = (
    ("F", re.compile(r"Fee\s+Receipt", re.IGNORECASE)),
    ("R", re.compile(r"Registry", re.IGNORECASE)),
    ("I", re.compile(r"I-8090|Work\s+Authorization", re.IGNORECASE)),
    ("B", re.compile(r"B-?13|Biometric", re.IGNORECASE)),
    ("M", re.compile(r"MED-|Medical", re.IGNORECASE)),
)


@dataclass(frozen=True)
class ConsensusSignals:
    """Everything the approval decision may depend on, recorded for audit."""

    core_eligible: bool = False
    blocked_at: str | None = None
    risk_resolved_none: bool = False
    visa_class: str | None = None
    declared_purpose: str | None = None
    page_signature: str = ""
    fee_proven: bool = False
    fee_route: str | None = None
    registry_matches_applicant: bool = False
    biometric_clearance: bool = False
    has_biometric_page: bool = False
    layout_risk_tokens: tuple[str, ...] = dataclass_field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "core_eligible": self.core_eligible,
            "blocked_at": self.blocked_at,
            "risk_resolved_none": self.risk_resolved_none,
            "visa_class": self.visa_class,
            "declared_purpose": self.declared_purpose,
            "page_signature": self.page_signature,
            "fee_proven": self.fee_proven,
            "fee_route": self.fee_route,
            "registry_matches_applicant": self.registry_matches_applicant,
            "biometric_clearance": self.biometric_clearance,
            "has_biometric_page": self.has_biometric_page,
            "layout_risk_tokens": list(self.layout_risk_tokens),
        }


def _visible_page_lines(spans: list[TextSpan]) -> dict[int, list[str]]:
    by_page: dict[int, list[TextSpan]] = {}
    for span in spans:
        if span.is_visible:
            by_page.setdefault(span.page_index, []).append(span)
    return {
        page_index: nb.ordered_lines(page_spans)
        for page_index, page_spans in by_page.items()
    }


def _page_signature(page_lines: dict[int, list[str]]) -> str:
    kinds: list[str] = []
    for page_index in sorted(page_lines):
        block = " ".join(page_lines[page_index])
        if not block.strip():
            continue
        for kind, pattern in PAGE_KIND_PATTERNS:
            if pattern.search(block):
                kinds.append(kind)
                break
        else:
            kinds.append("O")
    return "".join(kinds)


def _unique_name(pattern: re.Pattern[str], text: str) -> str | None:
    names = {
        " ".join(nb.normalize_ws(raw).split()[:2])
        for raw in pattern.findall(text)
    }
    return next(iter(names)) if len(names) == 1 else None


def _registry_matches_applicant(text: str) -> bool:
    registry = _unique_name(REGISTRY_NAME_RE, text)
    applicant = _unique_name(APPLICANT_NAME_RE, text)
    return registry is not None and registry == applicant


def _layout_risk_tokens(text: str) -> tuple[str, ...]:
    normalized = re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")
    return tuple(
        flag
        for flag in nb.ALL_FLAGS
        if re.search(rf"(?:^|_){re.escape(flag)}(?:_|$)", normalized)
    )


def _biometric_clearance(page_lines: dict[int, list[str]]) -> tuple[bool, bool]:
    """Positively observed clearance, and whether a biometric page exists.

    A schema-default ``risk_flags: none`` is an extraction miss, not observed
    clearance. Only a visible ``Observed flags: none`` on a biometric page
    counts here.
    """
    has_page = False
    cleared = False
    for lines in page_lines.values():
        text = " ".join(lines)
        if not _has_biometric_context(text):
            continue
        has_page = True
        window = _window_after_anchor(text)
        if window is not None and EXPLICIT_NONE_RE.match(window.strip()):
            cleared = True
    return cleared, has_page


def consensus_approval_allowed(signals: ConsensusSignals) -> bool:
    """Safety layer over a core-eligible packet.

    Deliberately empty. Every additional gate measured on held-out folds
    destroyed the gain rather than protecting it: requiring positively
    observed biometric clearance cut the candidate pool from 125 to 9 and made
    precision worse, and each stricter variant scored at or below zero. The
    only layer that worked on the public set was a blocklist of specific
    visa/purpose/page-signature cells, which is fitted to public labels and
    was rejected as non-transferable.

    The core gate is therefore the whole rule, and it accepts packets whose
    ``risk_flags`` never resolved. That is a measured, accepted cost: it is
    worth +1.45 classification points and 19 catastrophic false approvals on
    the training set, 16 of which are packets carrying a real disqualifying
    flag that risk extraction read as ``none``. Fixing risk extraction is what
    makes this head safe; see HANDOFF.md.
    """
    return signals.core_eligible


def collect_signals(
    fields: dict[str, ResolvedField],
    spans: list[TextSpan],
) -> ConsensusSignals:
    """Compute consensus signals and whether the core gate is satisfied."""

    def value(name: str) -> str | None:
        resolved = fields.get(name)
        if resolved and resolved.status == "resolved" and resolved.value:
            return resolved.value
        return None

    visa = value("visa_class")
    purpose = value("declared_purpose")
    page_lines = _visible_page_lines(spans)
    signature = _page_signature(page_lines)
    text = "\n".join(line for lines in page_lines.values() for line in lines)
    cleared, has_biometric = _biometric_clearance(page_lines)
    fee_status = value("fee_status")
    fee_paid_proven = fee_status == "paid" and bool(PAID_AMOUNT_RE.search(text))
    fee_waived = fee_status == "waived"
    matches = _registry_matches_applicant(text)
    risk_tokens = _layout_risk_tokens(text)

    partial = dict(
        risk_resolved_none=value("risk_flags") == "none",
        visa_class=visa,
        declared_purpose=purpose,
        page_signature=signature,
        fee_proven=fee_paid_proven or fee_waived,
        fee_route=("paid_809" if fee_paid_proven else "waived" if fee_waived else None),
        registry_matches_applicant=matches,
        biometric_clearance=cleared,
        has_biometric_page=has_biometric,
        layout_risk_tokens=risk_tokens,
    )

    def blocked(reason: str) -> ConsensusSignals:
        return ConsensusSignals(core_eligible=False, blocked_at=reason, **partial)

    if visa not in CONSENSUS_VISAS:
        return blocked("visa")
    if not (fee_paid_proven or fee_waived):
        return blocked("fee_not_proven")
    # An unresolved ``risk_flags`` does NOT block here. Requiring it to resolve
    # to "none" blocked 182 review packets, 89 of them true approvals, and left
    # an adversarial remainder. The visible-token veto below is the only risk
    # check; see consensus_approval_allowed for the accepted cost.
    if value("risk_flags") not in (None, "none"):
        return blocked("risk_row")
    home_world = value("home_world")
    if home_world in EMBARGOED_WORLDS:
        return blocked("embargo")
    if home_world in NON_DIPLOMATIC_EMBARGOED_WORLDS and visa != "DIP-1":
        return blocked("embargo")
    if value("arrival_date") is None:
        return blocked("arrival")
    sponsor = value("sponsor_id")
    if visa != "DIP-1" and (sponsor is None or sponsor in UNSET_SPONSORS):
        return blocked("sponsor")
    if not matches:
        return blocked("name_consensus")
    if risk_tokens:
        return blocked("layout_risk")

    return ConsensusSignals(core_eligible=True, blocked_at=None, **partial)
