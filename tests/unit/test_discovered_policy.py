from mib_pipeline.adjudication.discovered_policy import (
    apply_discovered_revocations,
    strong_sponsor_provenance,
)
from mib_pipeline.types import (
    BoundingBox,
    CasePrediction,
    EvidenceCandidate,
    ResolvedField,
)


def _candidate(
    *,
    source: str = "native_pdf",
    page: int = 0,
    case_id: str | None = "MIB-000117",
    value: str = "SPN-2718",
) -> EvidenceCandidate:
    return EvidenceCandidate(
        field="sponsor_id",
        raw_value=value,
        normalized_value=value,
        case_id=case_id,
        applicant_id=None,
        page_index=page,
        bbox=BoundingBox(10, 10, 80, 20),
        document_type="intake_form",
        source_type=source,
        trust_tier=80,
        extraction_method="label_regex",
        extraction_confidence=0.9,
        visible=True,
        supporting_text=f"Sponsor ID: {value}",
    )


def _prediction(
    *,
    adjudication: str = "NEEDS_REVIEW",
    visa: str = "MED-3",
    sponsor: str = "SPN-2718",
) -> CasePrediction:
    return CasePrediction(
        case_id="MIB-000117",
        applicant_name="Astra Vale",
        species_code="HUMAN",
        home_world="Earth",
        visa_class=visa,
        sponsor_id=sponsor,
        arrival_date="2026-04-01",
        declared_purpose="research",
        risk_flags="none",
        fee_status="unknown",
        adjudication=adjudication,  # type: ignore[arg-type]
        confidence=0.2,
    )


def _diagnostics(
    *,
    visa_status: str = "resolved",
    sponsor_status: str = "resolved",
    strong: bool = True,
    rules: list[str] | None = None,
) -> dict[str, object]:
    return {
        "case_id": "MIB-000117",
        "adjudication": "NEEDS_REVIEW",
        "field_status": {
            "visa_class": visa_status,
            "sponsor_id": sponsor_status,
        },
        "sponsor_provenance_strong": strong,
        "triggered_rules": list(rules or ["SAFE_DEFAULT_REVIEW"]),
        "confidence_pathway": "safe_default_review",
    }


def test_native_case_linked_sponsor_is_strong_provenance():
    candidate = _candidate()
    field = ResolvedField(
        field="sponsor_id",
        value="SPN-2718",
        chosen=candidate,
        status="resolved",
    )
    strong, detail = strong_sponsor_provenance(
        field,
        active_case_id="MIB-000117",
    )
    assert strong is True
    assert detail["native_or_liteparse"] is True


def test_two_ocr_pages_are_strong_but_one_page_is_not():
    first = _candidate(source="tesseract", page=0)
    second = _candidate(source="tesseract", page=1)
    field = ResolvedField(
        field="sponsor_id",
        value="SPN-2718",
        chosen=first,
        alternatives=[second],
        status="resolved",
    )
    strong, detail = strong_sponsor_provenance(
        field,
        active_case_id="MIB-000117",
    )
    assert strong is True
    assert detail["linked_pages"] == [1, 2]

    field.alternatives = []
    assert (
        strong_sponsor_provenance(field, active_case_id="MIB-000117")[0]
        is False
    )


def test_adjacent_case_sponsor_support_is_not_strong():
    candidate = _candidate(case_id="MIB-999999")
    field = ResolvedField(
        field="sponsor_id",
        value="SPN-2718",
        chosen=candidate,
        status="resolved",
    )
    assert (
        strong_sponsor_provenance(field, active_case_id="MIB-000117")[0]
        is False
    )


def test_discovered_revocation_changes_only_strict_review_case():
    prediction = _prediction()
    diagnostics = _diagnostics()
    changed = apply_discovered_revocations(
        [prediction],
        [diagnostics],
        {"SPN-2718"},
    )
    assert changed == 1
    assert prediction.adjudication == "DENIED"
    assert prediction.confidence == 0.97
    assert diagnostics["discovered_revocation_applied"] is True
    assert diagnostics["triggered_rules"] == [
        "SAFE_DEFAULT_REVIEW",
        "SPONSOR_REVOKED_DISCOVERED:SPN-2718",
    ]


def test_discovered_revocation_preserves_all_safety_controls():
    controls = [
        (_prediction(adjudication="APPROVED"), _diagnostics()),
        (_prediction(visa="DIP-1"), _diagnostics()),
        (_prediction(), _diagnostics(visa_status="missing")),
        (_prediction(), _diagnostics(sponsor_status="conflicting")),
        (_prediction(), _diagnostics(strong=False)),
        (
            _prediction(),
            _diagnostics(rules=["MANUAL_FINDING:NEEDS_REVIEW"]),
        ),
    ]
    changed = apply_discovered_revocations(
        [prediction for prediction, _ in controls],
        [diagnostics for _, diagnostics in controls],
        {"SPN-2718"},
    )
    assert changed == 0
    assert [prediction.adjudication for prediction, _ in controls] == [
        "APPROVED",
        "NEEDS_REVIEW",
        "NEEDS_REVIEW",
        "NEEDS_REVIEW",
        "NEEDS_REVIEW",
        "NEEDS_REVIEW",
    ]
