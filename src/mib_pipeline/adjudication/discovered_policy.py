from __future__ import annotations

from mib_pipeline.confidence.heuristic import PATHWAY_CONFIDENCE
from mib_pipeline.types import CasePrediction, EvidenceCandidate, ResolvedField

DISCOVERED_REVOKED_RULE = "SPONSOR_REVOKED_DISCOVERED"


def strong_sponsor_provenance(
    sponsor_field: ResolvedField | None,
    *,
    active_case_id: str,
) -> tuple[bool, dict[str, object]]:
    """Require native support or exact agreement on two packet pages."""
    if (
        sponsor_field is None
        or sponsor_field.status != "resolved"
        or sponsor_field.value is None
        or sponsor_field.chosen is None
    ):
        return False, {
            "value": sponsor_field.value if sponsor_field is not None else None,
            "native_or_liteparse": False,
            "linked_pages": [],
            "support_count": 0,
        }

    support = [
        candidate
        for candidate in (sponsor_field.chosen, *sponsor_field.alternatives)
        if _supports_resolved_sponsor(
            candidate,
            sponsor_id=sponsor_field.value,
            active_case_id=active_case_id,
        )
    ]
    linked_pages = sorted({candidate.page_index + 1 for candidate in support})
    native_or_liteparse = any(
        candidate.source_type in {"native_pdf", "liteparse"} for candidate in support
    )
    strong = native_or_liteparse or len(linked_pages) >= 2
    return strong, {
        "value": sponsor_field.value,
        "native_or_liteparse": native_or_liteparse,
        "linked_pages": linked_pages,
        "support_count": len(support),
    }


def _supports_resolved_sponsor(
    candidate: EvidenceCandidate,
    *,
    sponsor_id: str,
    active_case_id: str,
) -> bool:
    return bool(
        candidate.visible
        and candidate.trust_tier > 0
        and candidate.normalized_value == sponsor_id
        and candidate.case_id == active_case_id
    )


def apply_discovered_revocations(
    predictions: list[CasePrediction],
    diagnostics_rows: list[dict[str, object]],
    revoked_sponsor_ids: set[str],
) -> int:
    """Apply corpus-visible revocations to strictly eligible review cases.

    This rule is denial-only. It never changes an approval, an unresolved visa
    or sponsor, a diplomatic packet, or a case with any manual finding state.
    """
    diagnostics_by_case = {
        str(row["case_id"]): row for row in diagnostics_rows if row.get("case_id")
    }
    registry = sorted(revoked_sponsor_ids)
    changed = 0
    for row in diagnostics_rows:
        row["discovered_revoked_sponsor_registry"] = registry
        row["discovered_revocation_applied"] = False

    for prediction in predictions:
        diagnostics = diagnostics_by_case.get(prediction.case_id)
        if diagnostics is None:
            continue
        rules = [
            str(rule) for rule in diagnostics.get("triggered_rules", [])  # type: ignore[arg-type]
        ]
        field_status = diagnostics.get("field_status")
        if not isinstance(field_status, dict):
            continue
        if prediction.adjudication != "NEEDS_REVIEW":
            continue
        if any(rule.startswith("MANUAL_FINDING") for rule in rules):
            continue
        if field_status.get("visa_class") != "resolved":
            continue
        if field_status.get("sponsor_id") != "resolved":
            continue
        if prediction.visa_class == "DIP-1":
            continue
        if prediction.sponsor_id not in revoked_sponsor_ids:
            continue
        if diagnostics.get("sponsor_provenance_strong") is not True:
            continue

        prediction.adjudication = "DENIED"
        prediction.confidence = PATHWAY_CONFIDENCE["denied"]
        rule = f"{DISCOVERED_REVOKED_RULE}:{prediction.sponsor_id}"
        rules.append(rule)
        diagnostics["triggered_rules"] = rules
        diagnostics["adjudication"] = "DENIED"
        diagnostics["confidence_pathway"] = "denied"
        diagnostics["discovered_revocation_applied"] = True
        changed += 1

    return changed
