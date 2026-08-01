"""Lazy, failure-contained RapidOCR adapter for bounded risk crops."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from mib_pipeline.ocr.risk_preprocess import RiskImageVariant, bbox_to_render_pixels
from mib_pipeline.types import BoundingBox, TextSpan


def _as_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


@lru_cache(maxsize=1)
def _cached_engine() -> Any:
    from rapidocr import RapidOCR

    return RapidOCR()


def clear_engine_cache() -> None:
    _cached_engine.cache_clear()


def _result_parts(result: Any) -> tuple[list[Any], list[Any], list[Any]]:
    if result is None:
        return [], [], []
    if isinstance(result, dict):
        return (
            _as_sequence(result.get("boxes")),
            _as_sequence(result.get("txts") or result.get("texts")),
            _as_sequence(result.get("scores")),
        )
    boxes = getattr(result, "boxes", None)
    texts = getattr(result, "txts", None)
    if texts is None:
        texts = getattr(result, "texts", None)
    scores = getattr(result, "scores", None)
    if boxes is not None or texts is not None or scores is not None:
        return _as_sequence(boxes), _as_sequence(texts), _as_sequence(scores)
    if isinstance(result, (tuple, list)):
        parts = list(result)
        if len(parts) >= 3:
            return _as_sequence(parts[0]), _as_sequence(parts[1]), _as_sequence(parts[2])
    return [], [], []


def _polygon_box(polygon: Any) -> tuple[float, float, float, float] | None:
    try:
        points = list(polygon)
        if len(points) < 4:
            return None
        coords = [(float(point[0]), float(point[1])) for point in points]
    except (TypeError, ValueError, IndexError):
        return None
    return (
        min(x for x, _ in coords),
        min(y for _, y in coords),
        max(x for x, _ in coords),
        max(y for _, y in coords),
    )


def read_risk_variant(
    variant: RiskImageVariant,
    *,
    page_index: int,
) -> tuple[list[TextSpan], str | None]:
    """Read one crop and return only repository-native ``TextSpan`` objects."""
    try:
        result = _cached_engine()(variant.to_image())
    except Exception as exc:  # noqa: BLE001 - optional engine must fail locally
        return [], f"rapidocr_error:{type(exc).__name__}"
    boxes, texts, scores = _result_parts(result)
    if not boxes or not texts:
        return [], "rapidocr_empty_result"
    spans: list[TextSpan] = []
    for index, (polygon, text) in enumerate(zip(boxes, texts)):
        if text is None or not str(text).strip():
            continue
        bounds = _polygon_box(polygon)
        if bounds is None:
            continue
        confidence = 0.0
        if index < len(scores):
            try:
                confidence = max(0.0, min(1.0, float(scores[index])))
            except (TypeError, ValueError):
                confidence = 0.0
        x0, y0, x1, y1 = bounds
        mapped = bbox_to_render_pixels(
            BoundingBox(x0, y0, x1, y1, "render_pixels"),
            variant,
        )
        spans.append(
            TextSpan(
                text=str(text).strip(),
                page_index=page_index,
                bbox=mapped,
                source="rapidocr",
                confidence=confidence,
                is_visible=True,
                visibility_reasons=(
                    f"ocr_variant:{variant.variant}",
                    "ocr_engine:rapidocr",
                ),
            )
        )
    if not spans:
        return [], "rapidocr_malformed_or_blank_result"
    return spans, None
