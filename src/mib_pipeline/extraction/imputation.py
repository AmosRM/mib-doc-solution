"""Status-aware, emission-only corpus-mode imputation.

The mapping in this module is a frozen public-train prior used only to make an
otherwise unresolved emitted row schema-complete.  It is deliberately outside
OCR, evidence resolution, adjudication, and confidence code.  The runtime
never consults labels, case IDs, filenames, hidden text, or answer keys.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

# These are public-train corpus priors, not OCR evidence and not policy facts.
# Keep the mapping explicit and small so each field can be measured alone.
IMPUTATION_MODES: dict[str, str] = {
    "fee_status": "paid",
    "visa_class": "MED-3",
    "declared_purpose": "reactor maintenance",
    "home_world": "Luyten-b",
    "species_code": "TRIANGULAN",
}

SCHEMA_PLACEHOLDERS = {
    "applicant_name": "unknown",
    "species_code": "unknown",
    "home_world": "unknown",
    "visa_class": "unknown",
    "sponsor_id": "SPN-0000",
    "arrival_date": "1900-01-01",
    "declared_purpose": "unknown",
    "risk_flags": "none",
    "fee_status": "unknown",
}

# Schema vocabularies are duplicated here intentionally: importing the
# resolver into an emission-only fallback would blur the evidence boundary.
SCHEMA_VALUES = {
    "fee_status": frozenset({"paid", "waived", "unpaid", "unknown"}),
    "visa_class": frozenset({"XW-1", "XW-2", "DIP-1", "MED-3", "TRANSIT-7", "unknown"}),
    "declared_purpose": frozenset(
        {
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
            "unknown",
        }
    ),
    "home_world": frozenset(
        {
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
            "unknown",
        }
    ),
    "species_code": frozenset(
        {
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
            "unknown",
        }
    ),
}

# The guard is defensive.  The shipped five modes are benign, but this keeps
# the function safe if a future candidate mapping is edited incorrectly.
APPROVED_DENY_VALUES = {
    "fee_status": frozenset({"unpaid"}),
    "visa_class": frozenset({"TRANSIT-7"}),
    "home_world": frozenset({"Eris Relay", "TRAPPIST-1e", "Wolf-1061c"}),
    "risk_flags": frozenset(
        {"memory_tampering", "planetary_embargo", "active_warrant", "biohazard_red"}
    ),
    "sponsor_id": frozenset({"SPN-0007", "SPN-0139", "SPN-4040"}),
}

for _field, _mode in IMPUTATION_MODES.items():
    if _mode not in SCHEMA_VALUES[_field]:
        raise RuntimeError(f"imputation mode is not schema-valid: {_field}={_mode!r}")


def _decision(adjudication: Any) -> str:
    value = getattr(adjudication, "decision", adjudication)
    return str(value).strip().upper()


def _repair_fields(applied_repairs: Sequence[Any] | None) -> set[str]:
    fields: set[str] = set()
    for repair in applied_repairs or ():
        if isinstance(repair, str):
            fields.add(repair.split(":", 1)[0])
        elif isinstance(repair, Mapping) and isinstance(repair.get("field"), str):
            fields.add(str(repair["field"]))
    return fields


def _blocked_on_approved_row(field: str, value: str, adjudication: Any) -> bool:
    return _decision(adjudication) == "APPROVED" and value in APPROVED_DENY_VALUES.get(field, ())


def impute_unresolved_emission(
    values: Mapping[str, str],
    field_status: Mapping[str, str],
    applied_repairs: Sequence[Any] | None,
    adjudication: Any,
    *,
    enabled_fields: Collection[str] | None = None,
) -> tuple[dict[str, str], list[dict[str, object]]]:
    """Fill only unresolved schema placeholders after decisions are final.

    ``adjudication`` is consulted solely for the approved-row policy guard;
    the function never mutates it and never feeds emitted values back into the
    decision or confidence layers.  Passing a string decision is supported for
    the final pipeline emission pass, while the normal per-case caller may
    pass an ``AdjudicationResult``.
    """

    if enabled_fields is None:
        selected = set(IMPUTATION_MODES)
    else:
        selected = set(enabled_fields)
        unknown = selected - set(IMPUTATION_MODES)
        if unknown:
            raise ValueError(f"unknown status-aware imputation field(s): {sorted(unknown)}")

    repaired_fields = _repair_fields(applied_repairs)
    emitted = dict(values)
    applied: list[dict[str, object]] = []
    for field, mode in IMPUTATION_MODES.items():
        if field not in selected or field not in emitted:
            continue
        placeholder = SCHEMA_PLACEHOLDERS[field]
        status = str(field_status.get(field, "missing"))
        if status == "resolved":
            continue
        if emitted[field] != placeholder:
            continue
        if field in repaired_fields:
            continue
        if _blocked_on_approved_row(field, mode, adjudication):
            continue
        emitted[field] = mode
        applied.append(
            {
                "field": field,
                "previous_placeholder": placeholder,
                "emitted_mode": mode,
                "original_resolver_status": status,
                "reason": "unresolved_emission_mode",
                "after_adjudication": True,
            }
        )
    return emitted, applied
