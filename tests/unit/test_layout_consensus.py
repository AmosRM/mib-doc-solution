from mib_pipeline.adjudication.consensus import (
    collect_signals,
    consensus_approval_allowed,
)
from mib_pipeline.types import BoundingBox, ResolvedField, TextSpan


def _span(text: str, x0: float, y0: float, *, page_index: int = 0) -> TextSpan:
    return TextSpan(
        text=text,
        page_index=page_index,
        bbox=BoundingBox(x0, y0, x0 + max(20, len(text) * 6), y0 + 10, "pdf_points"),
        source="native_pdf",
        confidence=1.0,
        is_visible=True,
    )


def _fields(**overrides) -> dict[str, ResolvedField]:
    values = {
        "visa_class": "XW-2",
        "fee_status": "paid",
        "risk_flags": "none",
        "home_world": "Kepler-186f",
        "arrival_date": "2026-04-17",
        "sponsor_id": "SPN-1042",
        "declared_purpose": "research",
    }
    values.update(overrides)
    return {
        name: ResolvedField(
            field=name,
            value=value,
            chosen=None,
            status="missing" if value is None else "resolved",
        )
        for name, value in values.items()
    }


def _clean_packet() -> list[TextSpan]:
    return [
        _span("MIB Fee Receipt", 10, 10),
        _span("Amount: $809.00", 10, 30),
        _span("Planetary Registry Extract", 10, 10, page_index=1),
        _span("Registry Name", 10, 30, page_index=1),
        _span("Veenax Oriix", 120, 30, page_index=1),
        _span("Applicant: Veenax Oriix", 10, 50, page_index=1),
    ]


def test_clean_packet_is_core_eligible():
    signals = collect_signals(_fields(), _clean_packet())
    assert signals.core_eligible
    assert consensus_approval_allowed(signals)
    assert signals.fee_route == "paid_809"


def test_unresolved_risk_does_not_block():
    """Deliberate and documented: this is the head's accepted CFA cost."""
    signals = collect_signals(_fields(risk_flags=None), _clean_packet())
    assert signals.core_eligible
    assert signals.risk_resolved_none is False


def test_resolved_risk_flag_blocks():
    signals = collect_signals(_fields(risk_flags="biohazard_red"), _clean_packet())
    assert not signals.core_eligible
    assert signals.blocked_at == "risk_row"


def test_visible_risk_token_blocks_even_when_field_is_none():
    spans = _clean_packet() + [_span("Observed flags: biohazard_red", 10, 90)]
    signals = collect_signals(_fields(), spans)
    assert not signals.core_eligible
    assert signals.blocked_at == "layout_risk"
    assert "biohazard_red" in signals.layout_risk_tokens


def test_fee_paid_without_visible_amount_is_not_proven():
    spans = [s for s in _clean_packet() if "809" not in s.text]
    signals = collect_signals(_fields(), spans)
    assert not signals.core_eligible
    assert signals.blocked_at == "fee_not_proven"


def test_waived_fee_needs_no_amount():
    spans = [s for s in _clean_packet() if "809" not in s.text]
    signals = collect_signals(_fields(fee_status="waived"), spans)
    assert signals.core_eligible
    assert signals.fee_route == "waived"


def test_name_disagreement_blocks():
    spans = [
        s for s in _clean_packet() if "Applicant" not in s.text
    ] + [_span("Applicant: Solnax Solzarn", 10, 50, page_index=1)]
    signals = collect_signals(_fields(), spans)
    assert not signals.core_eligible
    assert signals.blocked_at == "name_consensus"


def test_transit_7_is_never_eligible():
    signals = collect_signals(_fields(visa_class="TRANSIT-7"), _clean_packet())
    assert not signals.core_eligible
    assert signals.blocked_at == "visa"


def test_embargoed_world_blocks():
    signals = collect_signals(_fields(home_world="Eris Relay"), _clean_packet())
    assert not signals.core_eligible
    assert signals.blocked_at == "embargo"


def test_non_diplomatic_embargo_blocks_non_dip_only():
    blocked = collect_signals(_fields(home_world="Wolf-1061c"), _clean_packet())
    assert blocked.blocked_at == "embargo"
    allowed = collect_signals(
        _fields(home_world="Wolf-1061c", visa_class="DIP-1"), _clean_packet()
    )
    assert allowed.core_eligible


def test_missing_sponsor_blocks_unless_diplomatic():
    blocked = collect_signals(_fields(sponsor_id=None), _clean_packet())
    assert blocked.blocked_at == "sponsor"
    allowed = collect_signals(
        _fields(sponsor_id=None, visa_class="DIP-1"), _clean_packet()
    )
    assert allowed.core_eligible


def test_unresolved_arrival_blocks():
    signals = collect_signals(_fields(arrival_date=None), _clean_packet())
    assert not signals.core_eligible
    assert signals.blocked_at == "arrival"


def test_signals_are_recorded_even_when_blocked():
    signals = collect_signals(_fields(visa_class="TRANSIT-7"), _clean_packet())
    payload = signals.to_dict()
    assert payload["blocked_at"] == "visa"
    assert payload["registry_matches_applicant"] is True
    assert payload["fee_proven"] is True
