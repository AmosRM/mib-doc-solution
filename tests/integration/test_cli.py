from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import fitz

from tests.fixtures.make_fixtures import (
    write_clean_intake,
    write_denied_warrant,
    write_hidden_text_trap,
    write_revoked_sponsor,
)

ROOT = Path(__file__).resolve().parents[2]


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    return env


def _run_cli(
    input_dir: Path,
    output_path: Path,
    *,
    workers: int | None = None,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-m",
        "mib_pipeline.cli",
        str(input_dir),
        str(output_path),
    ]
    if workers is not None:
        command.extend(["--workers", str(workers)])
    return subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=_cli_env(),
    )


def test_cli_writes_schema_valid_jsonl(tmp_path: Path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    write_clean_intake(pdf_dir / "a.pdf")
    write_denied_warrant(pdf_dir / "b.pdf")
    write_revoked_sponsor(pdf_dir / "c.pdf")
    write_hidden_text_trap(pdf_dir / "d.pdf")

    output = tmp_path / "predictions.jsonl"
    result = _run_cli(pdf_dir, output)
    assert result.returncode == 0, result.stderr
    assert output.exists()

    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    assert len(rows) >= 3
    case_ids = [row["case_id"] for row in rows]
    assert case_ids == sorted(case_ids)

    by_id = {row["case_id"]: row for row in rows}
    assert by_id["MIB-100001"]["adjudication"] == "APPROVED"
    assert by_id["MIB-100002"]["adjudication"] == "DENIED"
    assert by_id["MIB-100004"]["adjudication"] == "DENIED"

    # Hidden biohazard decoy must not force denial when visible flags are none.
    assert by_id["MIB-100003"]["risk_flags"] == "none"
    assert by_id["MIB-100003"]["adjudication"] in {"APPROVED", "NEEDS_REVIEW"}

    for row in rows:
        assert row["fee_status"] in {"paid", "waived", "unpaid", "unknown"}
        assert 0.0 <= float(row["confidence"]) <= 1.0


def test_cli_continues_past_broken_pdf(tmp_path: Path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    write_clean_intake(pdf_dir / "good.pdf")
    (pdf_dir / "bad.pdf").write_bytes(b"not a real pdf")

    output = tmp_path / "predictions.jsonl"
    result = _run_cli(pdf_dir, output)
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    assert any(row["case_id"] == "MIB-100001" for row in rows)


def test_parallel_workers_match_serial_output(tmp_path: Path):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    write_clean_intake(pdf_dir / "a.pdf")
    write_denied_warrant(pdf_dir / "b.pdf")
    write_revoked_sponsor(pdf_dir / "c.pdf")

    serial_output = tmp_path / "serial.jsonl"
    parallel_output = tmp_path / "parallel.jsonl"
    serial = _run_cli(pdf_dir, serial_output, workers=1)
    parallel = _run_cli(pdf_dir, parallel_output, workers=2)

    assert serial.returncode == 0, serial.stderr
    assert parallel.returncode == 0, parallel.stderr
    assert parallel_output.read_bytes() == serial_output.read_bytes()


def test_deterministic_discovery_order(tmp_path: Path):
    from mib_pipeline.pdf.manifest import discover_pdfs

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    for name in ["c.pdf", "a.pdf", "B.pdf"]:
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), f"Case ID: MIB-20000{ord(name[0]) % 10}", fontsize=12)
        doc.save(pdf_dir / name)
        doc.close()

    names = [path.name for path in discover_pdfs(pdf_dir)]
    assert names == sorted(names, key=lambda value: value.casefold())


def test_cli_rejects_bad_usage():
    result = subprocess.run(
        [sys.executable, "-m", "mib_pipeline.cli"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=_cli_env(),
    )
    assert result.returncode != 0
