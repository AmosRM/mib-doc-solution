from __future__ import annotations

import json
import os
from pathlib import Path

from tests.fixtures.make_fixtures import write_clean_intake, write_sparse_scan_like


ROOT = Path(__file__).resolve().parents[2]


def test_flags_off_keeps_v4_diagnostics_absent_and_does_not_load_rapidocr(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    write_clean_intake(pdf_dir / "clean.pdf")
    output = tmp_path / "predictions.jsonl"
    diagnostics = tmp_path / "diagnostics.jsonl"
    env = os.environ.copy()
    env.pop("MIB_ENABLE_RISK_OCR_V4", None)
    env["MIB_DIAGNOSTICS_PATH"] = str(diagnostics)
    env["PYTHONPATH"] = str(ROOT / "src")

    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "mib_pipeline.cli", str(pdf_dir), str(output)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    row = json.loads(diagnostics.read_text().splitlines()[0])
    assert "risk_ocr_v4_enabled" not in row
    assert "rapidocr" not in sys.modules


def test_enabled_route_emits_bounded_diagnostics_after_unresolved_risk(monkeypatch, tmp_path):
    from mib_pipeline import pipeline
    from mib_pipeline.ocr.risk_v4 import RiskOCRV4Result

    pdf = tmp_path / "sparse.pdf"
    write_sparse_scan_like(pdf)
    calls = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return RiskOCRV4Result(
            candidate=None,
            readings=(),
            screened_pages=0,
            full_ocr_pages=1,
            rejection_reasons={"test": 1},
            elapsed_ms=12.5,
        )

    monkeypatch.setenv("MIB_ENABLE_RISK_OCR_V4", "1")
    monkeypatch.setenv("MIB_RISK_OCR_ENGINE", "ensemble")
    monkeypatch.setenv("MIB_RISK_ALLOW_EXPLICIT_NONE", "0")
    monkeypatch.setattr(pipeline, "run_risk_ocr_v4", fake_run)
    _prediction, diagnostics = pipeline.process_pdf(pdf)

    assert calls
    assert diagnostics["risk_ocr_v4_enabled"] is True
    assert diagnostics["risk_ocr_engine"] == "ensemble"
    assert diagnostics["risk_explicit_none_enabled"] is False
    assert diagnostics["risk_ocr_reading_count"] == 0
    assert diagnostics["risk_ocr_candidate_count"] == 0
    assert diagnostics["risk_ocr_elapsed_ms"] == 12.5
    assert "raw_lines" not in diagnostics
