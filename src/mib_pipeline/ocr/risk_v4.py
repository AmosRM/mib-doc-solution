"""Targeted Risk OCR v4 runtime cascade, kept behind explicit feature flags."""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass

from PIL import Image, ImageOps

from mib_pipeline.extraction.risk import extract_risk_ocr_readings
from mib_pipeline.ocr.rapidocr_adapter import read_risk_variant
from mib_pipeline.ocr.risk_fusion import RiskOCRReading, fuse_risk_readings
from mib_pipeline.ocr.risk_preprocess import RiskImageVariant
from mib_pipeline.ocr.risk_router_v4 import route_all_pages
from mib_pipeline.ocr.tesseract import risk_row_ocr_variants
from mib_pipeline.pdf.render import render_page_png
from mib_pipeline.types import EvidenceCandidate, TextSpan


@dataclass(frozen=True)
class RiskOCRV4Result:
    candidate: EvidenceCandidate | None
    readings: tuple[RiskOCRReading, ...]
    screened_pages: int
    full_ocr_pages: int
    rejection_reasons: dict[str, int]
    elapsed_ms: float


def _rapid_variant(png: bytes, dpi: int) -> RiskImageVariant:
    image = Image.open(io.BytesIO(png)).convert("L")
    height = max(1, round(image.height * 0.34))
    width = max(1, min(image.width, round(image.width * 0.82)))
    crop = ImageOps.autocontrast(image.crop((0, 0, width, height)))
    return RiskImageVariant(
        family="grayscale_autocontrast",
        variant="risk_rapidocr_gray",
        pixel_buffer=crop.tobytes(),
        width=crop.width,
        height=crop.height,
        mode=crop.mode,
        crop_x0=0,
        crop_y0=0,
        crop_width=width,
        crop_height=height,
        dpi=dpi,
        deskew_angle_degrees=0.0,
    )


def _env_bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0") == "1"


def run_risk_ocr_v4(
    pdf_path,
    *,
    active_case_id: str,
    all_spans: list[TextSpan],
    page_count: int,
    base_risk_resolved: bool,
) -> RiskOCRV4Result:
    engine = os.environ.get("MIB_RISK_OCR_ENGINE", "ensemble")
    allow_none = _env_bool("MIB_RISK_ALLOW_EXPLICIT_NONE")
    readings: list[RiskOCRReading] = []
    rejection_reasons: dict[str, int] = {}
    full_pages = 0
    started = time.perf_counter()
    # Route A is used for the measured candidate: OCR only the bounded top risk
    # crop on every page.  Routing never consults truth, filenames, or names.
    route = route_all_pages(page_count=page_count)
    for page_index in route.pages:
        png = render_page_png(pdf_path, page_index, dpi=300)
        original = Image.open(io.BytesIO(png)).convert("L")
        page_readings: list[RiskOCRReading] = []
        if engine in {"tesseract", "ensemble"}:
            variants = risk_row_ocr_variants(png, page_index=page_index)
            for _family, _variant, variant_spans in variants:
                page_readings.extend(
                    extract_risk_ocr_readings(
                        list(all_spans) + list(variant_spans),
                        original_image=original,
                    )
                )
        if engine == "ensemble":
            rapid_spans, reason = read_risk_variant(
                _rapid_variant(png, 300),
                page_index=page_index,
            )
            if reason:
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            page_readings.extend(
                extract_risk_ocr_readings(
                    list(all_spans) + list(rapid_spans),
                    original_image=original,
                )
            )
        # Route A counts distinct rendered pages, not individual engine calls.
        full_pages += 1
        readings.extend(page_readings)
    candidate = fuse_risk_readings(
        readings,
        active_case_id=active_case_id,
        base_risk_resolved=base_risk_resolved,
        allow_explicit_none=allow_none,
    )
    return RiskOCRV4Result(
        candidate=candidate,
        readings=tuple(readings),
        screened_pages=route.screened_pages,
        full_ocr_pages=full_pages,
        rejection_reasons=rejection_reasons,
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
    )
