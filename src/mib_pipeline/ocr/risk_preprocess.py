"""Deterministic image preparation and original-pixel visibility checks for risk OCR."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Iterable

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

from mib_pipeline.types import BoundingBox


MAX_DESKEW_DEGREES = 12.0
DESKEW_STEP_DEGREES = 1.0
DEFAULT_MIN_TONAL_SPREAD = 20
DEFAULT_MIN_INK_FRACTION = 0.05
VISIBILITY_PADDING_PIXELS = 2


@dataclass(frozen=True)
class RiskImageVariant:
    """An immutable description of one bounded risk crop.

    Pixel bytes are stored rather than a mutable PIL object.  ``to_image`` is
    intentionally the only conversion used by OCR adapters.
    """

    family: str
    variant: str
    pixel_buffer: bytes
    width: int
    height: int
    mode: str
    crop_x0: int
    crop_y0: int
    crop_width: int
    crop_height: int
    dpi: int
    deskew_angle_degrees: float

    def to_image(self) -> Image.Image:
        return Image.frombytes(
            self.mode,
            (self.width, self.height),
            self.pixel_buffer,
        )


@dataclass(frozen=True)
class TokenVisibility:
    accepted: bool
    tonal_spread: int
    ink_fraction: float
    rejection_reason: str | None


def _grayscale(image: Image.Image) -> Image.Image:
    return image.convert("L")


def _dark_pixel_score(image: Image.Image, angle: float) -> float:
    """Score horizontal line concentration after a deterministic rotation."""
    rotated = image.rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=255,
    )
    # A fixed threshold prevents contrast or image size from changing the
    # orientation search.  Row counts are squared so text rows dominate.
    mask = rotated.point(lambda value: 1 if value < 190 else 0)
    rows = [sum(mask.crop((0, y, mask.width, y + 1)).getdata()) for y in range(mask.height)]
    if not rows:
        return 0.0
    mean = sum(rows) / len(rows)
    variance = sum((count - mean) ** 2 for count in rows) / len(rows)
    return variance


def estimate_deskew_angle(image: Image.Image, *, max_degrees: float = MAX_DESKEW_DEGREES) -> float:
    """Estimate a bounded angle; return zero when there is insufficient structure."""
    grayscale = _grayscale(image)
    # Orientation is a low-frequency decision.  Bound the probe size so the
    # fixed angle grid cannot dominate OCR runtime on high-DPI renders.
    probe = grayscale.copy()
    probe.thumbnail((800, 400), Image.Resampling.BILINEAR)
    dark = sum(1 for value in probe.getdata() if value < 190)
    if dark < max(20, probe.width * probe.height // 5000):
        return 0.0
    candidates = [
        round(-min(abs(max_degrees), MAX_DESKEW_DEGREES) + index * DESKEW_STEP_DEGREES, 3)
        for index in range(int(2 * min(abs(max_degrees), MAX_DESKEW_DEGREES) / DESKEW_STEP_DEGREES) + 1)
    ]
    scored = [(_dark_pixel_score(probe, angle), angle) for angle in candidates]
    best_score, best_angle = max(scored, key=lambda item: (item[0], -abs(item[1]), -item[1]))
    if best_score <= 0.0:
        return 0.0
    return max(-MAX_DESKEW_DEGREES, min(MAX_DESKEW_DEGREES, float(best_angle)))


def _adaptive_threshold(image: Image.Image) -> Image.Image:
    grayscale = _grayscale(image)
    # Box blur gives a deterministic local background without adding an OCR
    # dependency.  The fixed offset keeps faint genuine ink available.
    background = grayscale.filter(ImageFilter.BoxBlur(9))
    difference = ImageChops.subtract(background, grayscale)
    return difference.point(lambda value: 0 if value >= 10 else 255, mode="L")


def _apply_family(image: Image.Image, family: str) -> Image.Image:
    if family == "grayscale_autocontrast":
        return ImageOps.autocontrast(_grayscale(image))
    if family == "grayscale_clahe":
        # ImageOps.equalize is the Pillow-only deterministic local-contrast
        # fallback used until a second OCR engine's OpenCV dependency is judged.
        return ImageOps.equalize(_grayscale(image))
    if family == "adaptive_threshold":
        return _adaptive_threshold(image)
    raise ValueError(f"unknown risk preprocessing family: {family}")


def build_risk_variants(
    image: Image.Image | bytes,
    *,
    dpi: int = 300,
    top_fraction: float = 0.34,
    x1_fraction: float = 0.82,
    families: Iterable[str] = (
        "grayscale_autocontrast",
        "grayscale_clahe",
        "adaptive_threshold",
    ),
) -> tuple[RiskImageVariant, ...]:
    """Create the small deterministic R1 search space for one rendered page."""
    source = Image.open(io.BytesIO(image)) if isinstance(image, bytes) else image
    grayscale = _grayscale(source)
    width = max(1, min(grayscale.width, round(grayscale.width * x1_fraction)))
    height = max(1, min(grayscale.height, round(grayscale.height * top_fraction)))
    crop = grayscale.crop((0, 0, width, height))
    deskew = estimate_deskew_angle(crop)
    aligned = crop.rotate(
        -deskew,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=255,
    )
    result: list[RiskImageVariant] = []
    for family in families:
        prepared = _apply_family(aligned, family)
        result.append(
            RiskImageVariant(
                family=family,
                variant=f"risk_{family}",
                pixel_buffer=prepared.tobytes(),
                width=prepared.width,
                height=prepared.height,
                mode=prepared.mode,
                crop_x0=0,
                crop_y0=0,
                crop_width=width,
                crop_height=height,
                dpi=dpi,
                deskew_angle_degrees=deskew,
            )
        )
    return tuple(result)


def bbox_to_render_pixels(
    bbox: BoundingBox,
    variant: RiskImageVariant,
) -> BoundingBox:
    """Map a crop-space box back to unrotated rendered-page coordinates."""
    if bbox.coordinate_space != "render_pixels":
        raise ValueError("risk OCR boxes must be in render_pixels space")
    points = [
        (bbox.x0, bbox.y0),
        (bbox.x1, bbox.y0),
        (bbox.x1, bbox.y1),
        (bbox.x0, bbox.y1),
    ]
    if variant.deskew_angle_degrees:
        radians = math.radians(variant.deskew_angle_degrees)
        center_x = variant.crop_width / 2.0
        center_y = variant.crop_height / 2.0
        transformed = []
        for x, y in points:
            dx, dy = x - center_x, y - center_y
            transformed.append(
                (
                    dx * math.cos(radians) - dy * math.sin(radians) + center_x,
                    dx * math.sin(radians) + dy * math.cos(radians) + center_y,
                )
            )
        points = transformed
    return BoundingBox(
        min(x for x, _ in points) + variant.crop_x0,
        min(y for _, y in points) + variant.crop_y0,
        max(x for x, _ in points) + variant.crop_x0,
        max(y for _, y in points) + variant.crop_y0,
        coordinate_space="render_pixels",
    )


def _percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 255
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))]


def assess_original_pixel_visibility(
    image: Image.Image,
    boxes: Iterable[BoundingBox],
    *,
    min_tonal_spread: int = DEFAULT_MIN_TONAL_SPREAD,
    min_ink_fraction: float = DEFAULT_MIN_INK_FRACTION,
) -> tuple[TokenVisibility, ...]:
    """Require each exact token box to contain visible original-pixel ink."""
    grayscale = _grayscale(image)
    results: list[TokenVisibility] = []
    for bbox in boxes:
        if bbox.coordinate_space != "render_pixels":
            results.append(TokenVisibility(False, 0, 0.0, "wrong_coordinate_space"))
            continue
        left = max(0, math.floor(bbox.x0))
        top = max(0, math.floor(bbox.y0))
        right = min(grayscale.width, math.ceil(bbox.x1))
        bottom = min(grayscale.height, math.ceil(bbox.y1))
        if bbox.x1 <= bbox.x0 or bbox.y1 <= bbox.y0:
            results.append(TokenVisibility(False, 0, 0.0, "empty_box"))
            continue
        if left >= right or top >= bottom or bbox.x0 < 0 or bbox.y0 < 0 or bbox.x1 > grayscale.width or bbox.y1 > grayscale.height:
            results.append(TokenVisibility(False, 0, 0.0, "out_of_bounds"))
            continue
        core = list(grayscale.crop((left, top, right, bottom)).getdata())
        pad_left = max(0, left - VISIBILITY_PADDING_PIXELS)
        pad_top = max(0, top - VISIBILITY_PADDING_PIXELS)
        pad_right = min(grayscale.width, right + VISIBILITY_PADDING_PIXELS)
        pad_bottom = min(grayscale.height, bottom + VISIBILITY_PADDING_PIXELS)
        local = list(grayscale.crop((pad_left, pad_top, pad_right, pad_bottom)).getdata())
        spread = _percentile(core, 0.95) - _percentile(core, 0.05)
        background = _percentile(local, 0.75)
        ink_fraction = sum(value <= background - 10 for value in core) / len(core)
        accepted = spread >= min_tonal_spread and ink_fraction >= min_ink_fraction
        reason = None if accepted else "insufficient_original_pixel_visibility"
        results.append(TokenVisibility(accepted, spread, round(ink_fraction, 6), reason))
    return tuple(results)
