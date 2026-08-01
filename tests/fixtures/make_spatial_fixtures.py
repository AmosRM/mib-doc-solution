#!/usr/bin/env python3
"""Synthetic PDFs exercising spatial label→value layouts."""

from __future__ import annotations

from pathlib import Path

import fitz


def _two_column_page(page, rows: list[tuple[str, str]], *, label_x=68.0, value_x=203.0, y0=140.0):
    """Draw label/value rows where values have slightly smaller y0 (real MIB quirk)."""
    y = y0
    for label, value in rows:
        page.insert_text((value_x, y), value, fontsize=11, color=(0, 0, 0))
        page.insert_text((label_x, y + 1.1), label, fontsize=11, color=(0, 0, 0))
        y += 24


def write_same_line_right(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 40), "FORM I-8090: Extraterrestrial Work Authorization Intake", fontsize=12)
    _two_column_page(
        page,
        [
            ("Case ID", "MIB-200001"),
            ("Applicant", "Zed Zarnax"),
            ("Species Code", "ORION_GRAYS"),
            ("Home World", "Kepler-186f"),
            ("Visa Class", "XW-2"),
            ("Sponsor ID", "SPN-1042"),
            ("Arrival Date", "2026-04-17"),
            ("Declared Purpose", "research"),
        ],
    )
    page2 = doc.new_page()
    page2.insert_text((50, 40), "MIB Fee Receipt", fontsize=12)
    _two_column_page(
        page2,
        [
            ("Case ID", "MIB-200001"),
            ("Fee Status", "paid"),
            ("Amount", "$809.00"),
        ],
        label_x=88.0,
        value_x=238.0,
        y0=120.0,
    )
    doc.save(path)
    doc.close()


def write_value_below_label(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 40), "FORM I-8090: Extraterrestrial Work Authorization Intake", fontsize=12)
    rows = [
        ("Applicant", "Luma Voss"),
        ("Species Code", "TRIANGULAN"),
        ("Home World", "Gliese-581g"),
        ("Arrival Date", "2026-05-03"),
        ("Declared Purpose", "diplomatic"),
        ("Fee Status", "waived"),
    ]
    y = 120
    for label, value in rows:
        page.insert_text((72, y), label, fontsize=11, color=(0, 0, 0))
        page.insert_text((72, y + 14), value, fontsize=11, color=(0, 0, 0))
        y += 40
    page.insert_text((72, y), "Case ID", fontsize=11)
    page.insert_text((72, y + 14), "MIB-200002", fontsize=11)
    page.insert_text((72, y + 40), "Visa Class", fontsize=11)
    page.insert_text((72, y + 54), "DIP-1", fontsize=11)
    page.insert_text((72, y + 80), "Sponsor ID", fontsize=11)
    page.insert_text((72, y + 94), "SPN-3001", fontsize=11)
    doc.save(path)
    doc.close()


def write_multiline_label(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 40), "FORM I-8090: Extraterrestrial Work Authorization Intake", fontsize=12)
    # Split "Declared" / "Purpose" vertically, value to the right of the block.
    page.insert_text((68, 160), "Declared", fontsize=11)
    page.insert_text((68, 172), "Purpose", fontsize=11)
    page.insert_text((203, 166), "reactor maintenance", fontsize=11)
    page.insert_text((68, 210), "Fee", fontsize=11)
    page.insert_text((68, 222), "Status", fontsize=11)
    page.insert_text((203, 216), "paid", fontsize=11)
    page.insert_text((68, 260), "Arrival", fontsize=11)
    page.insert_text((68, 272), "Date", fontsize=11)
    page.insert_text((203, 266), "2026-01-15", fontsize=11)
    page.insert_text((68, 310), "Case ID", fontsize=11)
    page.insert_text((203, 309), "MIB-200003", fontsize=11)
    page.insert_text((68, 340), "Applicant", fontsize=11)
    page.insert_text((203, 339), "Krell Onix", fontsize=11)
    page.insert_text((68, 370), "Species Code", fontsize=11)
    page.insert_text((203, 369), "KAIJU_MICRO", fontsize=11)
    page.insert_text((68, 400), "Home World", fontsize=11)
    page.insert_text((203, 399), "Titan Freeport", fontsize=11)
    page.insert_text((68, 430), "Visa Class", fontsize=11)
    page.insert_text((203, 429), "XW-1", fontsize=11)
    page.insert_text((68, 460), "Sponsor ID", fontsize=11)
    page.insert_text((203, 459), "SPN-1042", fontsize=11)
    doc.save(path)
    doc.close()


def write_two_column_swap_trap(path: Path) -> None:
    """Classic failure: value y0 < label y0; reading-order neighbor would swap."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 40), "FORM I-8090: Extraterrestrial Work Authorization Intake", fontsize=12)
    _two_column_page(
        page,
        [
            ("Applicant", "Nova Quill"),
            ("Species Code", "ANDROMEDAN"),
            ("Home World", "Europa Station"),
            ("Visa Class", "MED-3"),
            ("Sponsor ID", "SPN-2201"),
            ("Arrival Date", "2026-03-01"),
            ("Declared Purpose", "medical consult"),
        ],
    )
    page.insert_text((68, 360), "Case ID", fontsize=11)
    page.insert_text((203, 359), "MIB-200004", fontsize=11)
    page2 = doc.new_page()
    page2.insert_text((50, 40), "MIB Fee Receipt", fontsize=12)
    _two_column_page(page2, [("Fee Status", "unpaid"), ("Case ID", "MIB-200004")], label_x=88, value_x=238, y0=120)
    doc.save(path)
    doc.close()


def write_ocr_duplicate_native_preferred(path: Path) -> None:
    """Native correct values plus a decoy OCR-like second column of wrong text."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 40), "FORM I-8090: Extraterrestrial Work Authorization Intake", fontsize=12)
    _two_column_page(
        page,
        [
            ("Applicant", "Ixodane Luzarn"),
            ("Species Code", "VENUSIAN_MYCELIAL"),
            ("Home World", "Barnard-c"),
            ("Arrival Date", "2026-02-10"),
            ("Declared Purpose", "reactor maintenance"),
            ("Fee Status", "paid"),
        ],
    )
    # Far-right decoys that must not win over native same-line values.
    page.insert_text((420, 161), "ORION_GRAYS", fontsize=11, color=(0.7, 0.7, 0.7))
    page.insert_text((420, 185), "Kepler-186f", fontsize=11, color=(0.7, 0.7, 0.7))
    page.insert_text((68, 360), "Case ID", fontsize=11)
    page.insert_text((203, 359), "MIB-200005", fontsize=11)
    page.insert_text((68, 390), "Visa Class", fontsize=11)
    page.insert_text((203, 389), "DIP-1", fontsize=11)
    page.insert_text((68, 420), "Sponsor ID", fontsize=11)
    page.insert_text((203, 419), "SPN-4732", fontsize=11)
    doc.save(path)
    doc.close()


def write_neighboring_labels_only(path: Path) -> None:
    """Labels stacked with no values — must not assign label text as values."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 40), "FORM I-8090: Extraterrestrial Work Authorization Intake", fontsize=12)
    y = 140
    for label in [
        "Applicant",
        "Species Code",
        "Home World",
        "Arrival Date",
        "Declared Purpose",
        "Fee Status",
        "Case ID",
    ]:
        page.insert_text((68, y), label, fontsize=11)
        y += 24
    page.insert_text((203, 140 + 24 * 6), "MIB-200006", fontsize=11)
    doc.save(path)
    doc.close()


def main() -> None:
    out = Path(__file__).resolve().parent / "spatial_pdfs"
    out.mkdir(parents=True, exist_ok=True)
    write_same_line_right(out / "same_line_right.pdf")
    write_value_below_label(out / "value_below.pdf")
    write_multiline_label(out / "multiline_label.pdf")
    write_two_column_swap_trap(out / "swap_trap.pdf")
    write_ocr_duplicate_native_preferred(out / "native_preferred.pdf")
    write_neighboring_labels_only(out / "labels_only.pdf")
    print(f"wrote spatial fixtures to {out}")


if __name__ == "__main__":
    main()
