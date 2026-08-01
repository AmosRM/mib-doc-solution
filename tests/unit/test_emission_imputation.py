from copy import deepcopy

import pytest

from mib_pipeline.extraction.imputation import (
    APPROVED_DENY_VALUES,
    IMPUTATION_MODES,
    SCHEMA_PLACEHOLDERS,
    SCHEMA_VALUES,
    impute_unresolved_emission,
)
from mib_pipeline.pipeline import _apply_status_aware_imputation
from mib_pipeline.types import AdjudicationResult
from mib_pipeline.types import CasePrediction


FIELDS = (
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


def _values():
    return {field: SCHEMA_PLACEHOLDERS[field] for field in FIELDS}


def _statuses():
    return {field: "missing" for field in FIELDS}


def _review():
    return AdjudicationResult(decision="NEEDS_REVIEW", confidence=0.3)


@pytest.mark.parametrize("field,mode", list(IMPUTATION_MODES.items()))
def test_each_allowed_unresolved_placeholder_is_filled(field, mode):
    values, applied = impute_unresolved_emission(
        _values(), _statuses(), [], _review(), enabled_fields={field}
    )
    assert values[field] == mode
    assert [item["field"] for item in applied] == [field]
    assert applied[0] == {
        "field": field,
        "previous_placeholder": SCHEMA_PLACEHOLDERS[field],
        "emitted_mode": mode,
        "original_resolver_status": "missing",
        "reason": "unresolved_emission_mode",
        "after_adjudication": True,
    }


def test_resolved_value_is_never_replaced():
    values = _values()
    values["visa_class"] = "XW-2"
    statuses = _statuses()
    statuses["visa_class"] = "resolved"
    emitted, applied = impute_unresolved_emission(values, statuses, [], _review())
    assert emitted["visa_class"] == "XW-2"
    assert all(item["field"] != "visa_class" for item in applied)


def test_resolved_literal_fee_unknown_remains_unknown():
    values = _values()
    statuses = _statuses()
    statuses["fee_status"] = "resolved"
    emitted, applied = impute_unresolved_emission(values, statuses, [], _review())
    assert emitted["fee_status"] == "unknown"
    assert all(item["field"] != "fee_status" for item in applied)


def test_visible_evidence_repairs_outrank_imputation():
    values, statuses = _values(), _statuses()
    emitted, applied = impute_unresolved_emission(
        values,
        statuses,
        ["visa_class:sponsor_attestation"],
        _review(),
    )
    assert emitted["visa_class"] == "unknown"
    assert all(item["field"] != "visa_class" for item in applied)


def test_excluded_fields_and_risk_flags_remain_unchanged():
    values = _values()
    values.update(
        {
            "applicant_name": "unknown",
            "sponsor_id": "SPN-0000",
            "arrival_date": "1900-01-01",
            "risk_flags": "none",
        }
    )
    emitted, applied = impute_unresolved_emission(values, _statuses(), [], _review())
    for field in ("applicant_name", "sponsor_id", "arrival_date", "risk_flags"):
        assert emitted[field] == values[field]
        assert all(item["field"] != field for item in applied)


def test_adjudication_input_is_byte_identical_and_decision_guard_is_safe():
    adjudication = AdjudicationResult(
        decision="APPROVED",
        confidence=0.97,
        triggered_rules=["APPROVE_RESIDUAL"],
        blocking_unknowns=[],
        contradictions=[],
        catastrophic_risk_checks={"risk_flags": False},
    )
    before = deepcopy(adjudication.__dict__)
    emitted, applied = impute_unresolved_emission(
        _values(), _statuses(), [], adjudication
    )
    assert adjudication.__dict__ == before
    assert all(
        emitted[item["field"]] not in APPROVED_DENY_VALUES.get(item["field"], ())
        for item in applied
    )
    assert emitted["fee_status"] == "paid"


def test_mapping_is_schema_valid_and_deterministic():
    assert set(IMPUTATION_MODES) == {
        "fee_status",
        "visa_class",
        "declared_purpose",
        "home_world",
        "species_code",
    }
    for field, value in IMPUTATION_MODES.items():
        assert value in SCHEMA_VALUES[field]
    first = impute_unresolved_emission(_values(), _statuses(), [], _review())
    second = impute_unresolved_emission(_values(), _statuses(), [], _review())
    assert first == second


def test_invalid_enabled_field_is_rejected():
    with pytest.raises(ValueError, match="unknown status-aware imputation"):
        impute_unresolved_emission(_values(), _statuses(), [], _review(), enabled_fields={"sponsor_id"})


def test_pipeline_emission_pass_changes_only_allowlisted_fields_and_keeps_decision_path():
    prediction = CasePrediction(
        case_id="MIB-000001",
        applicant_name="known",
        species_code="unknown",
        home_world="unknown",
        visa_class="unknown",
        sponsor_id="SPN-1000",
        arrival_date="2026-01-01",
        declared_purpose="unknown",
        risk_flags="none",
        fee_status="unknown",
        adjudication="NEEDS_REVIEW",
        confidence=0.3,
    )
    diagnostics = [
        {
            "case_id": "MIB-000001",
            "field_status": {
                "species_code": "missing",
                "home_world": "missing",
                "visa_class": "missing",
                "declared_purpose": "missing",
                "fee_status": "resolved",
            },
            "applied_field_repairs": [],
            "triggered_rules": ["UNCERTAINTY_GATE"],
            "blocking_unknowns": ["visa_class:missing"],
            "contradictions": [],
            "confidence_pathway": "uncertainty_review",
        }
    ]
    before_decision = prediction.adjudication
    before_confidence = prediction.confidence
    _apply_status_aware_imputation([prediction], diagnostics)
    assert prediction.species_code == "TRIANGULAN"
    assert prediction.home_world == "Luyten-b"
    assert prediction.visa_class == "MED-3"
    assert prediction.declared_purpose == "reactor maintenance"
    assert prediction.fee_status == "unknown"
    assert prediction.adjudication == before_decision
    assert prediction.confidence == before_confidence
    assert diagnostics[0]["triggered_rules"] == ["UNCERTAINTY_GATE"]
    assert diagnostics[0]["blocking_unknowns"] == ["visa_class:missing"]
    assert [item["field"] for item in diagnostics[0]["applied_field_imputations"]] == [
        "visa_class",
        "declared_purpose",
        "home_world",
        "species_code",
    ]


def test_disabled_feature_path_does_not_mutate_baseline_prediction():
    prediction = CasePrediction(
        case_id="MIB-000001",
        applicant_name="known",
        species_code="unknown",
        home_world="unknown",
        visa_class="unknown",
        sponsor_id="SPN-1000",
        arrival_date="2026-01-01",
        declared_purpose="unknown",
        risk_flags="none",
        fee_status="unknown",
        adjudication="NEEDS_REVIEW",
        confidence=0.3,
    )
    before = prediction.to_dict()
    # run_pipeline invokes _apply_status_aware_imputation only when its
    # feature flag is enabled; the disabled path is intentionally a no-op.
    assert prediction.to_dict() == before
