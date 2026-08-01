from mib_pipeline.ocr import rapidocr_adapter as adapter
from mib_pipeline.ocr.risk_preprocess import RiskImageVariant


def _variant():
    return RiskImageVariant(
        family="test",
        variant="risk_test",
        pixel_buffer=bytes([255] * 100),
        width=10,
        height=10,
        mode="L",
        crop_x0=100,
        crop_y0=40,
        crop_width=10,
        crop_height=10,
        dpi=300,
        deskew_angle_degrees=0,
    )


def test_polygon_boxes_offsets_and_confidence_are_normalized(monkeypatch):
    adapter.clear_engine_cache()
    calls = []

    class FakeEngine:
        def __call__(self, _image):
            calls.append(1)
            return {
                "boxes": [[[1, 2], [4, 2], [4, 6], [1, 6]]],
                "txts": ["Observed"],
                "scores": [1.5],
            }

    monkeypatch.setattr(adapter, "_cached_engine", lambda: FakeEngine())
    spans, reason = adapter.read_risk_variant(_variant(), page_index=3)
    assert reason is None
    assert len(spans) == 1
    assert spans[0].source == "rapidocr"
    assert spans[0].bbox.x0 == 101
    assert spans[0].bbox.y0 == 42
    assert spans[0].confidence == 1.0


def test_empty_and_malformed_results_fail_locally(monkeypatch):
    class Empty:
        def __call__(self, _image):
            return None

    monkeypatch.setattr(adapter, "_cached_engine", lambda: Empty())
    spans, reason = adapter.read_risk_variant(_variant(), page_index=0)
    assert spans == []
    assert reason == "rapidocr_empty_result"

    class Malformed:
        def __call__(self, _image):
            return {"boxes": [[[1, 2]]], "txts": ["bad"], "scores": [0.5]}

    monkeypatch.setattr(adapter, "_cached_engine", lambda: Malformed())
    spans, reason = adapter.read_risk_variant(_variant(), page_index=0)
    assert spans == []
    assert reason == "rapidocr_malformed_or_blank_result"


def test_cached_engine_factory_constructs_once(monkeypatch):
    adapter.clear_engine_cache()
    constructed = []

    class FakeEngine:
        def __init__(self):
            constructed.append(1)

        def __call__(self, _image):
            return {
                "boxes": [[[1, 2], [4, 2], [4, 6], [1, 6]]],
                "txts": ["flags"],
                "scores": [0.5],
            }

    monkeypatch.setitem(__import__("sys").modules, "rapidocr", type("M", (), {"RapidOCR": FakeEngine}))
    first, _ = adapter.read_risk_variant(_variant(), page_index=0)
    second, _ = adapter.read_risk_variant(_variant(), page_index=0)
    assert first and second
    assert len(constructed) == 1


def test_optional_dependency_is_not_imported_when_adapter_is_unused():
    # The adapter module itself contains no eager ``rapidocr`` import; the
    # import occurs only inside the cached engine factory.
    assert not hasattr(adapter, "rapidocr")
