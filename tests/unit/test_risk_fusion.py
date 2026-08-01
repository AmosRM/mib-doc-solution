from mib_pipeline.ocr.risk_fusion import RiskOCRReading, fuse_risk_readings


ACTIVE = "MIB-000123"


def _reading(value, *, engine="tesseract", family="gray", page=0, case_ids=None, context="strong", anchor="exact", visible=True, explicit_none=None, indeterminate=False, reasons=()):
    if explicit_none is None:
        explicit_none = value == "none"
    return RiskOCRReading(
        normalized_value=value,
        explicit_none=explicit_none,
        engine=engine,
        family=family,
        variant=f"{engine}_{family}",
        page_index=page,
        case_ids_on_page=frozenset(case_ids if case_ids is not None else {ACTIVE}),
        context_quality=context,
        anchor_quality=anchor,
        mean_confidence=0.9,
        supporting_text=f"Observed flags: {value}",
        original_pixel_visibility=visible,
        rejection_reasons=tuple(reasons),
        indeterminate=indeterminate,
    )


def _fuse(readings, *, none=False):
    return fuse_risk_readings(readings, active_case_id=ACTIVE, base_risk_resolved=False, allow_explicit_none=none)


def test_exact_cross_engine_positive_agreement():
    candidate = _fuse([_reading("biohazard_red"), _reading("biohazard_red", engine="rapidocr")])
    assert candidate is not None
    assert candidate.extraction_method == "biometric_flag_cross_engine"


def test_exact_two_family_positive_agreement():
    candidate = _fuse([_reading("active_warrant", family="gray"), _reading("active_warrant", family="threshold")])
    assert candidate is not None
    assert candidate.extraction_method == "biometric_flag_dual_preprocess"


def test_isolated_outlier_does_not_veto_supported_value():
    candidate = _fuse([
        _reading("biohazard_red", family="gray"),
        _reading("biohazard_red", family="threshold"),
        _reading("active_warrant", family="noise"),
    ])
    assert candidate is not None
    assert candidate.normalized_value == "biohazard_red"


def test_two_supported_values_conflict_and_subset_is_not_union():
    assert _fuse([
        _reading("biohazard_red", family="gray"),
        _reading("biohazard_red", family="threshold"),
        _reading("biohazard_red|illegible_biometrics", family="other"),
        _reading("biohazard_red|illegible_biometrics", family="other2"),
    ]) is None


def test_cross_engine_none_requires_exact_anchor_and_is_separate():
    candidate = _fuse([_reading("none"), _reading("none", engine="rapidocr")], none=True)
    assert candidate is not None
    assert candidate.extraction_method == "biometric_none_cross_engine"
    assert _fuse([_reading("none")], none=True) is None
    assert _fuse([_reading("none"), _reading("none", engine="rapidocr", anchor="fuzzy")], none=True) is None


def test_none_disabled_missing_and_positive_none_conflict_are_rejected():
    assert _fuse([_reading("none"), _reading("none", engine="rapidocr")]) is None
    assert _fuse([_reading(None), _reading(None, engine="rapidocr")], none=True) is None
    assert _fuse([_reading("none"), _reading("none", engine="rapidocr"), _reading("active_warrant", family="gray"), _reading("active_warrant", family="threshold")], none=True) is None


def test_case_linkage_context_visibility_and_indeterminate_gates_fail_closed():
    for kwargs in (
        {"case_ids": {"MIB-999999"}},
        {"case_ids": {ACTIVE, "MIB-999999"}},
        {"context": "none"},
        {"visible": False},
        {"indeterminate": True},
        {"reasons": ("hidden",)},
    ):
        assert _fuse([_reading("active_warrant", **kwargs), _reading("active_warrant", family="threshold", **kwargs)]) is None


def test_context_from_one_page_or_source_cannot_authorize_another():
    assert _fuse([_reading("active_warrant", page=0), _reading("active_warrant", engine="rapidocr", page=1)]) is None
    assert _fuse([_reading("active_warrant", context="strong"), _reading("active_warrant", engine="rapidocr", context="none")]) is None


def test_already_resolved_native_risk_is_never_overridden():
    assert fuse_risk_readings([_reading("active_warrant"), _reading("active_warrant", engine="rapidocr")], active_case_id=ACTIVE, base_risk_resolved=True) is None


def test_order_permutations_are_deterministic():
    readings = [_reading("biohazard_red", family="gray"), _reading("biohazard_red", family="threshold"), _reading("active_warrant", family="noise")]
    first = _fuse(readings)
    second = _fuse(list(reversed(readings)))
    assert first == second
