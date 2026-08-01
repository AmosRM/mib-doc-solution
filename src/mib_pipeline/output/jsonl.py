from __future__ import annotations

import json
import math
import os
import re
import tempfile
from datetime import date, datetime
from pathlib import Path

from mib_pipeline.types import CasePrediction

CASE_ID_RE = re.compile(r"^MIB-[0-9]{6}$")
SPONSOR_RE = re.compile(r"^SPN-[0-9]{4}$")
FEE_VALUES = {"paid", "waived", "unpaid", "unknown"}
ADJ_VALUES = {"APPROVED", "DENIED", "NEEDS_REVIEW"}
FIELD_ORDER = [
    "case_id",
    "applicant_name",
    "species_code",
    "home_world",
    "visa_class",
    "sponsor_id",
    "arrival_date",
    "declared_purpose",
    "risk_flags",
    "fee_status",
    "adjudication",
    "confidence",
]


def validate_prediction(row: dict[str, object]) -> list[str]:
    errors: list[str] = []
    missing = [field for field in FIELD_ORDER if field not in row]
    extra = sorted(set(row) - set(FIELD_ORDER))
    if missing:
        errors.append(f"missing fields {missing}")
    if extra:
        errors.append(f"unexpected fields {extra}")
    if missing:
        return errors

    for field in FIELD_ORDER:
        if field == "confidence":
            continue
        if not isinstance(row[field], str):
            errors.append(f"{field} must be a string")

    if not CASE_ID_RE.fullmatch(str(row["case_id"])):
        errors.append(f"invalid case_id {row['case_id']!r}")
    if not SPONSOR_RE.fullmatch(str(row["sponsor_id"])):
        errors.append(f"invalid sponsor_id {row['sponsor_id']!r}")
    if str(row["fee_status"]) not in FEE_VALUES:
        errors.append(f"invalid fee_status {row['fee_status']!r}")
    if str(row["adjudication"]) not in ADJ_VALUES:
        errors.append(f"invalid adjudication {row['adjudication']!r}")

    try:
        datetime.strptime(str(row["arrival_date"]), "%Y-%m-%d")
        date.fromisoformat(str(row["arrival_date"]))
    except ValueError:
        errors.append(f"invalid arrival_date {row['arrival_date']!r}")

    confidence = row["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        errors.append("confidence must be a number")
    elif not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
        errors.append("confidence must be within [0, 1]")

    return errors


def write_predictions_jsonl(path: str | Path, predictions: list[CasePrediction]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(predictions, key=lambda item: item.case_id)
    rows = [item.to_dict() for item in ordered]
    for index, row in enumerate(rows, start=1):
        errors = validate_prediction(row)
        if errors:
            raise ValueError(f"prediction {index} invalid: {'; '.join(errors)}")

    # Atomic write beside the requested path when possible; fall back to /tmp.
    tmp_dir = output.parent if os.access(output.parent, os.W_OK) else Path("/tmp")
    fd, tmp_name = tempfile.mkstemp(prefix=".predictions.", suffix=".jsonl.tmp", dir=str(tmp_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(output)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
