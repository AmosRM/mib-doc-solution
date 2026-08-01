from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from mib_pipeline.ocr.risk_preprocess import (
    RiskImageVariant,
    assess_original_pixel_visibility,
    bbox_to_render_pixels,
    build_risk_variants,
    estimate_deskew_angle,
)
from mib_pipeline.types import BoundingBox


def _text_image(text="Observed flags: biohazard_red", *, fill=20, size=(700, 220)):
    image = Image.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    draw.text((40, 90), text, fill=fill)
    return image


def test_positive_and_negative_rotation_are_bounded_and_deterministic():
    base = _text_image()
    positive = base.rotate(8, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)
    negative = base.rotate(-8, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)
    assert abs(estimate_deskew_angle(positive)) <= 12
    assert abs(estimate_deskew_angle(negative)) <= 12
    assert estimate_deskew_angle(positive) == estimate_deskew_angle(positive)


def test_low_contrast_and_dark_overlay_are_processed_without_randomness():
    low = _text_image(fill=210)
    variants_a = build_risk_variants(low, dpi=300)
    variants_b = build_risk_variants(low, dpi=300)
    assert [v.pixel_buffer for v in variants_a] == [v.pixel_buffer for v in variants_b]
    overlay = _text_image()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((0, 0, 700, 20), fill=40)
    assert build_risk_variants(overlay)


def test_too_few_lines_and_extreme_rotation_are_safe():
    blank = Image.new("L", (100, 100), 255)
    assert estimate_deskew_angle(blank) == 0.0
    extreme = _text_image().rotate(60, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)
    assert abs(estimate_deskew_angle(extreme)) <= 12


def test_bbox_offset_conversion_returns_render_space():
    variant = RiskImageVariant(
        family="test",
        variant="test",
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
    mapped = bbox_to_render_pixels(BoundingBox(2, 3, 6, 7, "render_pixels"), variant)
    assert mapped == BoundingBox(102, 43, 106, 47, "render_pixels")


def test_original_pixel_visibility_rejects_hidden_text_and_border_decoy():
    visible = _text_image(fill=20)
    hidden = _text_image(fill=250)
    bordered = Image.new("L", (100, 60), 255)
    draw = ImageDraw.Draw(bordered)
    draw.rectangle((10, 10, 90, 50), outline=0, width=3)
    draw.rectangle((20, 20, 80, 40), fill=250)
    box = BoundingBox(35, 20, 65, 40, "render_pixels")
    assert assess_original_pixel_visibility(visible, [BoundingBox(40, 90, 310, 115, "render_pixels")])[0].accepted
    assert not assess_original_pixel_visibility(hidden, [BoundingBox(40, 90, 310, 115, "render_pixels")])[0].accepted
    assert not assess_original_pixel_visibility(bordered, [box])[0].accepted


def test_visibility_handles_low_contrast_bounds_and_exact_threshold():
    image = Image.new("L", (40, 40), 200)
    draw = ImageDraw.Draw(image)
    draw.line((10, 10, 20, 20), fill=180, width=2)
    box = BoundingBox(8, 8, 23, 23, "render_pixels")
    result = assess_original_pixel_visibility(image, [box], min_tonal_spread=20, min_ink_fraction=0.05)[0]
    assert result.tonal_spread == 20
    assert result.accepted
    assert assess_original_pixel_visibility(image, [BoundingBox(-1, 0, 2, 2, "render_pixels")])[0].rejection_reason == "out_of_bounds"
    assert assess_original_pixel_visibility(image, [BoundingBox(0, 0, 0, 2, "render_pixels")])[0].rejection_reason == "empty_box"
