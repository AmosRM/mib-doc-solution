from __future__ import annotations

from dataclasses import replace

from mib_pipeline.types import EvidenceCandidate

LOCAL_CASE_MAX_VERTICAL_GAP = 72.0


def _vertical_gap(left: EvidenceCandidate, right: EvidenceCandidate) -> float:
    assert left.bbox is not None
    assert right.bbox is not None
    left_mid = (left.bbox.y0 + left.bbox.y1) / 2.0
    right_mid = (right.bbox.y0 + right.bbox.y1) / 2.0
    return abs(left_mid - right_mid)


def link_candidates_to_active_case(
    candidates: list[EvidenceCandidate],
    active_case_id: str,
) -> list[EvidenceCandidate]:
    """Attach page-local case provenance and exclude explicitly adjacent cases.

    A page with one visible case ID belongs to that case. On a mixed-case page,
    only a nearby case ID is treated as a local attachment; otherwise the
    packet's resolved active ID is used when visibly present on the page.
    Unlinked evidence is retained rather than guessed.
    """
    case_candidates_by_page: dict[int, list[EvidenceCandidate]] = {}
    for candidate in candidates:
        if (
            candidate.field == "case_id"
            and candidate.visible
            and candidate.trust_tier > 0
            and candidate.normalized_value
        ):
            case_candidates_by_page.setdefault(candidate.page_index, []).append(candidate)

    linked: list[EvidenceCandidate] = []
    for candidate in candidates:
        if candidate.field == "case_id":
            linked.append(candidate)
            continue

        page_cases = case_candidates_by_page.get(candidate.page_index, [])
        values = {case.normalized_value for case in page_cases}
        linked_case_id: str | None = candidate.case_id

        if linked_case_id is None and len(values) == 1:
            linked_case_id = next(iter(values))
        elif linked_case_id is None and len(values) > 1:
            local_cases = [
                case
                for case in page_cases
                if candidate.bbox is not None
                and case.bbox is not None
                and _vertical_gap(candidate, case) <= LOCAL_CASE_MAX_VERTICAL_GAP
            ]
            if local_cases:
                closest = min(local_cases, key=lambda case: _vertical_gap(candidate, case))
                linked_case_id = closest.normalized_value
            elif active_case_id in values:
                linked_case_id = active_case_id

        applicant_id = candidate.applicant_id
        if candidate.field == "applicant_name" and candidate.normalized_value:
            if len(candidate.normalized_value.split()) < 2:
                continue
            applicant_id = candidate.normalized_value

        if (
            candidate.extraction_method == "manual_sponsor_correction"
            and values != {active_case_id}
        ):
            continue

        if values == {active_case_id}:
            case_page_warning = "active_case_page_exact"
        elif values:
            case_page_warning = "ambiguous_case_page"
        else:
            case_page_warning = "case_page_unlinked"
        updated = replace(
            candidate,
            case_id=linked_case_id,
            applicant_id=applicant_id,
            warnings=(
                candidate.warnings
                if case_page_warning in candidate.warnings
                else candidate.warnings + (case_page_warning,)
            ),
        )
        if (
            candidate.field == "applicant_name"
            and linked_case_id is not None
            and linked_case_id != active_case_id
        ):
            continue
        linked.append(updated)

    return linked
