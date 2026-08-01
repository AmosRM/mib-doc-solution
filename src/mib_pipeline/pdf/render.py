from __future__ import annotations

from pathlib import Path

import fitz


def render_page_png(
    pdf_path: str | Path,
    page_index: int,
    *,
    dpi: int = 180,
    output_path: str | Path | None = None,
) -> bytes:
    """Render one PDF page to PNG bytes using PyMuPDF."""
    path = Path(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(path) as doc:
        if page_index < 0 or page_index >= doc.page_count:
            raise IndexError(f"page_index out of range: {page_index}")
        page = doc.load_page(page_index)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        png_bytes = pix.tobytes("png")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png_bytes)
    return png_bytes


def inspect_page_objects(pdf_path: str | Path, page_index: int) -> dict[str, object]:
    """Low-level page inspection for diagnostics and OCR routing."""
    path = Path(pdf_path)
    with fitz.open(path) as doc:
        page = doc.load_page(page_index)
        images = page.get_images(full=True)
        drawings = page.get_drawings()
        return {
            "page_index": page_index,
            "rotation": page.rotation,
            "mediabox": tuple(page.mediabox),
            "cropbox": tuple(page.cropbox),
            "image_count": len(images),
            "drawing_count": len(drawings),
            "text_chars": len(page.get_text("text") or ""),
        }
