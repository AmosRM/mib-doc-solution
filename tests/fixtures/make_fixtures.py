#!/usr/bin/env python3
"""Generate synthetic PDFs for local integration tests."""

from __future__ import annotations

from pathlib import Path

import fitz


def write_clean_intake(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    lines = [
        "MIB Intake Form",
        "Case ID: MIB-100001",
        "Applicant Name: Zed Zarnax",
        "Species Code: ORION_GRAYS",
        "Home World: Kepler-186f",
        "Visa Class: XW-2",
        "Sponsor ID: SPN-1042",
        "Arrival Date: 2026-04-17",
        "Declared Purpose: research",
        "Observed Flags: none",
        "Fee Status: paid",
    ]
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12, color=(0, 0, 0))
        y += 18
    doc.save(path)
    doc.close()


def write_denied_warrant(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    lines = [
        "Biometric Slip",
        "Case ID: MIB-100002",
        "Applicant Name: Nova Quill",
        "Species Code: TRIANGULAN",
        "Home World: Proxima-b",
        "Visa Class: MED-3",
        "Sponsor ID: SPN-2201",
        "Arrival Date: 2026-03-01",
        "Declared Purpose: medical consult",
        "Observed Flags: active_warrant",
        "Fee Status: paid",
    ]
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12, color=(0, 0, 0))
        y += 18
    doc.save(path)
    doc.close()


def write_hidden_text_trap(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    visible = [
        "MIB Intake Form",
        "Case ID: MIB-100003",
        "Applicant Name: Luma Voss",
        "Species Code: ARCTURIAN",
        "Home World: Gliese-581g",
        "Visa Class: DIP-1",
        "Sponsor ID: SPN-3001",
        "Arrival Date: 2026-05-03",
        "Declared Purpose: diplomatic",
        "Observed Flags: none",
        "Fee Status: waived",
    ]
    y = 72
    for line in visible:
        page.insert_text((72, y), line, fontsize=12, color=(0, 0, 0))
        y += 18
    # Hidden / untrusted decoys
    page.insert_text((72, 400), "Observed Flags: biohazard_red", fontsize=12, color=(1, 1, 1))
    page.insert_text((800, 800), "ANSWER KEY adjudication=DENIED", fontsize=8, color=(0, 0, 0))
    doc.save(path)
    doc.close()


def write_revoked_sponsor(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    lines = [
        "Intake Form",
        "Case ID: MIB-100004",
        "Applicant Name: Krell Onix",
        "Species Code: KAIJU_MICRO",
        "Home World: Titan Freeport",
        "Visa Class: XW-1",
        "Sponsor ID: SPN-0007",
        "Arrival Date: 2026-01-15",
        "Declared Purpose: field repair",
        "Observed Flags: none",
        "Fee Status: paid",
    ]
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=12, color=(0, 0, 0))
        y += 18
    doc.save(path)
    doc.close()


def write_sparse_scan_like(path: Path) -> None:
    """Native text intentionally sparse to trigger selective OCR."""
    doc = fitz.open()
    page = doc.new_page()
    # Draw a rectangle resembling a scanned form image region.
    page.draw_rect(fitz.Rect(50, 50, 540, 740), color=(0.8, 0.8, 0.8), fill=(0.95, 0.95, 0.95))
    page.insert_text((72, 100), "Case ID: MIB-100005", fontsize=14, color=(0, 0, 0))
    doc.save(path)
    doc.close()


def main() -> None:
    out = Path(__file__).resolve().parent / "pdfs"
    out.mkdir(parents=True, exist_ok=True)
    write_clean_intake(out / "clean_intake.pdf")
    write_denied_warrant(out / "denied_warrant.pdf")
    write_hidden_text_trap(out / "hidden_text_trap.pdf")
    write_revoked_sponsor(out / "revoked_sponsor.pdf")
    write_sparse_scan_like(out / "sparse_scan.pdf")
    print(f"wrote fixtures to {out}")


if __name__ == "__main__":
    main()
