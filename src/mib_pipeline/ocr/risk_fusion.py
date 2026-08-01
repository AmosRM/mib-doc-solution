"""Pure conservative fusion rules for targeted biometric risk readings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from mib_pipeline.extraction import baseline as nb
from mib_pipeline.types import BoundingBox, EvidenceCandidate


@dataclass(frozen=True)
class RiskOCRReading:
    normalized_value: str | None
    explicit_none: bool
    engine: str
    family: str
    variant: str
    page_index: int
    case_ids_on_page: frozenset[str]
    context_quality: str
    anchor_quality: str
    mean_confidence: float
    supporting_text: str
    bbox: BoundingBox | None = None
    anchor_bboxes: tuple[BoundingBox, ...] = ()
    value_bboxes: tuple[BoundingBox, ...] = ()
    original_pixel_visibility: bool = False
    rejection_reasons: tuple[str, ...] = ()
    indeterminate: bool = False


def _positive(value: str | None) -> bool:
    return bool(value and value != "none" and set(value.split("|")) <= set(nb.ALL_FLAGS))


def _valid_common(reading: RiskOCRReading, active_case_id: str) -> bool:
    return (
        reading.normalized_value is not None
        and reading.case_ids_on_page == frozenset({active_case_id})
        and reading.context_quality == "strong"
        and reading.anchor_quality in {"exact", "fuzzy"}
        and reading.original_pixel_visibility
        and not reading.indeterminate
        and not reading.rejection_reasons
    )


def _candidate(
    value: str,
    support: list[RiskOCRReading],
    *,
    extraction_method: str,
) -> EvidenceCandidate:
    chosen = max(support, key=lambda reading: (reading.mean_confidence, reading.engine, reading.variant))
    engines = sorted({reading.engine for reading in support})
    families = sorted({reading.family for reading in support})
    return EvidenceCandidate(
        field="risk_flags",
        raw_value=value,
        normalized_value=value,
        case_id=next(iter(chosen.case_ids_on_page)),
        applicant_id=None,
        page_index=chosen.page_index,
        bbox=chosen.bbox,
        document_type="biometric_slip",
        source_type="ocr_ensemble",
        trust_tier=85,
        extraction_method=extraction_method,
        extraction_confidence=min(reading.mean_confidence for reading in support),
        visible=True,
        supporting_text=(
            f"Observed flags -> {value}; engines={','.join(engines)}; "
            f"families={','.join(families)}"
        ),
        warnings=("ocr_ensemble_support",),
    )


def fuse_risk_readings(
    readings: list[RiskOCRReading],
    *,
    active_case_id: str,
    base_risk_resolved: bool,
    allow_explicit_none: bool = False,
) -> EvidenceCandidate | None:
    """Return one accepted candidate or fail closed.

    Support is counted only within one page.  Two supported, different values
    are a conflict even when one is a subset of the other.
    """
    if base_risk_resolved:
        return None
    valid = [reading for reading in readings if _valid_common(reading, active_case_id)]
    positives: dict[tuple[int, str], list[RiskOCRReading]] = defaultdict(list)
    none_readings: dict[int, list[RiskOCRReading]] = defaultdict(list)
    for reading in valid:
        if _positive(reading.normalized_value):
            positives[(reading.page_index, reading.normalized_value)].append(reading)  # type: ignore[arg-type]
        elif reading.normalized_value == "none" and reading.explicit_none:
            none_readings[reading.page_index].append(reading)

    supported_positive: dict[tuple[int, str], list[RiskOCRReading]] = {}
    for key, group in positives.items():
        engines = {reading.engine for reading in group}
        families = {reading.family for reading in group}
        if {"tesseract", "rapidocr"} <= engines or len(families) >= 2:
            supported_positive[key] = group

    supported_values = {
        (page, value): group for (page, value), group in supported_positive.items()
    }
    if supported_values and none_readings:
        return None
    if supported_values:
        # Conflicting supported readings on any active-case biometric page fail
        # closed; a subset is not silently unioned with its superset.
        distinct_values = {value for _, value in supported_values}
        if len(distinct_values) != 1:
            return None
        value = next(iter(distinct_values))
        pages = {page for page, _ in supported_values}
        if len(pages) != 1:
            return None
        support = next(group for (page, candidate_value), group in supported_values.items() if candidate_value == value)
        method = (
            "biometric_flag_cross_engine"
            if {reading.engine for reading in support} >= {"tesseract", "rapidocr"}
            else "biometric_flag_dual_preprocess"
        )
        return _candidate(value, support, extraction_method=method)

    if not allow_explicit_none:
        return None
    # Explicit none is asymmetric: exactly one page, both engines, no positive
    # reading anywhere, and both literal none tokens must be independently read.
    supported_none = {
        page: group
        for page, group in none_readings.items()
        if (
            {reading.engine for reading in group} >= {"tesseract", "rapidocr"}
            and all(reading.anchor_quality == "exact" for reading in group)
        )
    }
    if len(supported_none) != 1 or supported_positive:
        return None
    support = next(iter(supported_none.values()))
    return _candidate("none", support, extraction_method="biometric_none_cross_engine")
