from mib_pipeline.evidence.resolve import resolve_fields
from mib_pipeline.extraction.risk import (
    extract_agreed_risk_candidate,
    extract_risk_spatial_candidates,
)
from mib_pipeline.types import BoundingBox, TextSpan


def _span(text: str, x: float, y: float, *, source: str = "tesseract") -> TextSpan:
    return TextSpan(
        text=text,
        page_index=0,
        bbox=BoundingBox(x, y, x + max(20, len(text) * 6), y + 12),
        source=source,  # type: ignore[arg-type]
        confidence=0.9,
        is_visible=True,
    )


def test_word_level_ocr_flag_is_recovered_in_biometric_context():
    spans = [
        _span("FORM", 50, 30),
        _span("B-13:", 90, 30),
        _span("Biometric", 140, 30),
        _span("Scan", 210, 30),
        _span("Slip", 250, 30),
        _span("Observed", 70, 160),
        _span("flags:", 135, 160),
        _span("biohazard_red", 190, 160),
        _span("Packet", 50, 760),
        _span("MIB-000046", 100, 760),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "biohazard_red"


def test_multiple_split_flags_are_joined_and_sorted():
    spans = [
        _span("Biometric Scan Slip", 50, 30, source="native_pdf"),
        _span("Observed flags", 70, 160, source="native_pdf"),
        _span("identity_conflict", 190, 160, source="native_pdf"),
        _span("|", 300, 160, source="native_pdf"),
        _span("illegible_biometrics", 320, 160, source="native_pdf"),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "identity_conflict|illegible_biometrics"


def test_explicit_none_is_supported_but_missing_is_not_coerced():
    none_spans = [
        _span("Biometric Scan Slip", 50, 30),
        _span("Observed flags:", 70, 160),
        _span("none", 190, 160),
    ]
    missing_spans = [
        _span("Biometric Scan Slip", 50, 30),
        _span("Biometric confidence: 72%", 70, 160),
    ]
    assert resolve_fields(extract_risk_spatial_candidates(none_spans))["risk_flags"].value == "none"
    assert (
        resolve_fields(extract_risk_spatial_candidates(missing_spans))["risk_flags"].status
        == "missing"
    )


def test_explicit_none_survives_a_damaged_anchor_suffix():
    spans = [
        _span("Biometric Scan Slip", 50, 30),
        _span("Obeurend flage: none", 70, 160),
    ]

    resolved = resolve_fields(extract_risk_spatial_candidates(spans))

    assert resolved["risk_flags"].value == "none"


def test_dual_preprocess_risk_requires_cross_family_agreement():
    grayscale = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000123", 50, 70),
        _span("Observed flags: planetary_embargo", 50, 160),
    ]
    threshold = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000123", 50, 70),
        _span("Observed flags: planetary_embargo", 50, 160),
    ]

    candidate = extract_agreed_risk_candidate(
        [
            ("grayscale", "gray", grayscale),
            ("threshold", "threshold", threshold),
        ],
        active_case_id="MIB-000123",
        page_case_ids={"MIB-000123"},
    )

    assert candidate is not None
    assert candidate.normalized_value == "planetary_embargo"
    assert candidate.extraction_method == "biometric_flag_dual_preprocess"


def test_dual_preprocess_risk_rejects_conflict_and_ambiguous_page():
    none = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000123", 50, 70),
        _span("Observed flags: none", 50, 160),
    ]
    hard_flag = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000123", 50, 70),
        _span("Observed flags: active_warrant", 50, 160),
    ]

    assert (
        extract_agreed_risk_candidate(
            [
                ("grayscale", "gray", none),
                ("threshold", "threshold", hard_flag),
            ],
            active_case_id="MIB-000123",
            page_case_ids={"MIB-000123"},
        )
        is None
    )
    assert (
        extract_agreed_risk_candidate(
            [
                ("grayscale", "gray", none),
                ("threshold", "threshold", none),
            ],
            active_case_id="MIB-000123",
            page_case_ids={"MIB-000123", "MIB-999999"},
        )
        is None
    )


def test_flag_words_outside_biometric_context_are_ignored():
    spans = [
        _span("BARCODE PAYLOAD", 50, 30),
        _span("Observed flags:", 70, 160),
        _span("active_warrant", 190, 160),
    ]
    assert extract_risk_spatial_candidates(spans) == []


def test_common_ocr_damage_to_header_and_observed_anchor_is_tolerated():
    spans = [
        _span("Biometric", 50, 30),
        _span("Scan", 120, 30),
        _span("Siip", 165, 30),
        _span("Dbserved", 70, 160),
        _span("flags:", 135, 160),
        _span("illegible_biometrics", 190, 160),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "illegible_biometrics"


def test_form_b13_punctuation_damage_still_provides_context():
    spans = [
        _span("_FORM.B-13-Riometic", 50, 30),
        _span("Observed", 70, 160),
        _span("flags:", 135, 160),
        _span("planetary_embargo", 190, 160),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "planetary_embargo"


def test_far_right_noise_does_not_split_observed_flags_anchor():
    spans = [
        _span("SCAN", 1070, 180),
        _span("IMAGE", 1125, 180),
        _span("Observed", 75, 327),
        _span("fj", 1120, 326),
        _span("i", 1170, 328),
        _span("flags:", 152, 330),
        _span("illegible_biometrics", 198, 331),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "illegible_biometrics"


def test_closed_vocabulary_recovers_common_ocr_damage():
    spans = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000161", 50, 70),
        _span("Applicant: Orinax Solnax", 50, 100),
        _span("Species Match: ARCTURIAN", 50, 130),
        _span("Observed flags: actrve_warrant", 50, 160),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "active_warrant"


def test_damaged_header_and_anchor_require_multiple_form_markers():
    spans = [
        _span("FORM 2-12: Blometrie Scan Slip", 50, 30),
        _span("Case ID: MIB-000012", 50, 70),
        _span("Applicant: Nexdane Qormora", 50, 100),
        _span("Species Match: ALPHA_DRACONIAN", 50, 130),
        _span("Observed flags: bichaxard_ped", 50, 160),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "biohazard_red"


def test_missing_observed_word_is_allowed_on_strong_biometric_form():
    spans = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000896", 50, 70),
        _span("Applicant: Tekzam Qorvoss", 50, 100),
        _span("Species Match: ORION_GRAYS", 50, 130),
        _span("flags bohazard_red", 50, 160),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "biohazard_red"


def test_fuzzy_flag_is_rejected_without_biometric_context():
    spans = [
        _span("Sponsor Attestation Letter", 50, 30),
        _span("Case ID: MIB-000012", 50, 70),
        _span("risk flags: bichaxard_ped", 50, 160),
    ]
    assert extract_risk_spatial_candidates(spans) == []


def test_missing_risk_panel_is_not_fuzzy_matched():
    spans = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000225", 50, 70),
        _span("Applicant: Solara Vee", 50, 100),
        _span("Species Match: SIRIUS_AVIAN", 50, 130),
        _span("Observed flags: [RISK PANEL MISSING]", 50, 160),
    ]
    assert extract_risk_spatial_candidates(spans) == []


def test_exact_and_damaged_flags_are_combined():
    spans = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000932", 50, 70),
        _span("Applicant: Ariul Tekdane", 50, 100),
        _span("Species Match: JOVIAN_GASFORM", 50, 130),
        _span(
            "bbserved flags: biohazard _red, illegible_biometrics",
            50,
            160,
        ),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "biohazard_red|illegible_biometrics"


def test_damaged_observed_word_is_tolerated_in_biometric_context():
    spans = [
        _span("FORM B-13: Blometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000376", 50, 70),
        _span("Applicant: Xanul Xenix", 50, 100),
        _span("Species Match: ORION_GRAYS", 50, 130),
        _span("Obeerved flags: bichazard_red", 50, 160),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "biohazard_red"


def test_damaged_applicant_label_does_not_preempt_observed_flags():
    spans = [
        _span("13: Biometric scan sip", 50, 30),
        _span("Case ID: MIB-000201", 50, 70),
        _span("-ficant: Onkesh Arimora", 50, 100),
        _span("Species Match: SIRIUS_AVIAN", 50, 130),
        _span("Observed flags: planetary_embargo", 50, 160),
    ]
    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "planetary_embargo"


def test_damaged_two_word_anchor_is_recovered_only_in_biometric_context():
    biometric_spans = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000586", 50, 70),
        _span("Applicant: Veekesh Ixodane", 50, 100),
        _span("Species Match: ANDROMEDAN", 50, 130),
        _span("Observed fags: tegithe biometrics", 50, 160),
    ]
    unrelated_spans = [
        _span("Sponsor Attestation Letter", 50, 30),
        _span("Observed fags: tegithe biometrics", 50, 160),
    ]

    resolved = resolve_fields(extract_risk_spatial_candidates(biometric_spans))
    assert resolved["risk_flags"].value == "illegible_biometrics"
    assert extract_risk_spatial_candidates(unrelated_spans) == []


def test_split_heavily_damaged_flags_keep_unique_closed_vocabulary_match():
    spans = [
        _span("FORM B-13: Blometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000376", 50, 70),
        _span("Applicant: Xanul Xenix", 50, 100),
        _span("Species Match: ORION_GRAYS", 50, 130),
        _span(
            "Obeerved flags: blcharard_ ed, Megibe hiometice",
            50,
            160,
        ),
    ]

    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "biohazard_red|illegible_biometrics"


def test_severely_damaged_anchor_can_recover_exactly_one_close_flag():
    spans = [
        _span("FORM B-13: Biometric Scan Slip", 50, 30),
        _span("Case ID: MIB-000620", 50, 70),
        _span("Applicant: Tekul Ixozarn", 50, 100),
        _span("Species Match: JOVIAN_GASFORM", 50, 130),
        _span("Upservea tiags: spohsior_mismarcn", 50, 160),
    ]

    resolved = resolve_fields(extract_risk_spatial_candidates(spans))
    assert resolved["risk_flags"].value == "sponsor_mismatch"
