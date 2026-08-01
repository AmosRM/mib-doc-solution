from mib_pipeline.extraction.baseline import (
    normalize_case_id,
    normalize_date,
    normalize_fee_status,
    normalize_risk_flags,
    normalize_sponsor_id,
    normalize_visa_class,
)


def test_normalize_case_id_variants():
    assert normalize_case_id("Case MIB 000123") == "MIB-000123"
    assert normalize_case_id("MIB-000123") == "MIB-000123"
    assert normalize_case_id("no id here") is None


def test_normalize_sponsor_and_visa():
    assert normalize_sponsor_id("SPN 1042") == "SPN-1042"
    assert normalize_visa_class("visa XW2") == "XW-2"
    assert normalize_visa_class("TRANSIT-7") == "TRANSIT-7"


def test_normalize_date_and_fee():
    assert normalize_date("Arrival 2026/4/17") == "2026-04-17"
    assert normalize_date("04-17-2026") == "2026-04-17"
    assert normalize_date("2026-99-01") is None
    assert normalize_fee_status("Fee Status: PAID") == "paid"


def test_normalize_risk_flags():
    assert normalize_risk_flags("none") == "none"
    assert normalize_risk_flags("active_warrant|identity_conflict") == (
        "active_warrant|identity_conflict"
    )
    assert normalize_risk_flags("Observed: planetary embargo") == "planetary_embargo"
