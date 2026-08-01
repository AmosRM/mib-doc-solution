from __future__ import annotations

import json
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mib_pipeline.adjudication.engine import adjudicate
from mib_pipeline.adjudication.discovered_policy import (
    apply_discovered_revocations,
    strong_sponsor_provenance,
)
from mib_pipeline.adjudication.uncertainty import (
    critical_unreadable_fields,
    extract_packet_receipt_date,
    potentially_stale_arrival,
    stale_arrival_denial_supported,
    unresolved_sponsor_letter_pages,
)
from mib_pipeline.confidence.heuristic import (
    calibrate_confidence,
    confidence_pathway,
    score_confidence,
)
from mib_pipeline.evidence.link import link_candidates_to_active_case
from mib_pipeline.evidence.resolve import resolve_fields
from mib_pipeline.extraction.adjudication import (
    extract_adjudication_evidence,
    resolve_adjudication_evidence,
    verified_revoked_sponsor_ids,
)
from mib_pipeline.extraction.baseline import extract_field_candidates
from mib_pipeline.extraction.fee import (
    extract_agreed_fee_candidate,
    fee_receipt_context_pages,
    visible_case_ids_on_page as fee_case_ids_on_page,
)
from mib_pipeline.extraction.imputation import impute_unresolved_emission
from mib_pipeline.extraction.repair import repair_emitted_fields
from mib_pipeline.extraction.risk import (
    biometric_context_pages,
    extract_agreed_risk_candidate,
    visible_case_ids_on_page as risk_case_ids_on_page,
)
from mib_pipeline.ocr.tesseract import (
    fee_row_ocr_variants,
    maybe_ocr_manual_note_pages,
    maybe_ocr_pages,
    page_needs_ocr,
    risk_row_ocr_variants,
)
from mib_pipeline.ocr.risk_v4 import run_risk_ocr_v4
from mib_pipeline.output.jsonl import write_predictions_jsonl
from mib_pipeline.pdf.liteparse_adapter import extract_document_spans
from mib_pipeline.pdf.manifest import discover_pdfs
from mib_pipeline.pdf.pixel_visibility import verify_critical_pixel_visibility
from mib_pipeline.pdf.render import render_page_png
from mib_pipeline.types import CasePrediction, EvidenceCandidate, ResolvedField

LOGGER = logging.getLogger(__name__)
DEFAULT_WORKERS = 1

SCHEMA_PLACEHOLDERS = {
    "applicant_name": "unknown",
    "species_code": "unknown",
    "home_world": "unknown",
    "visa_class": "unknown",
    "sponsor_id": "SPN-0000",
    "arrival_date": "1900-01-01",
    "declared_purpose": "unknown",
    "risk_flags": "none",
    "fee_status": "unknown",
}


def _field_value(fields: dict[str, ResolvedField], name: str) -> str:
    resolved = fields.get(name)
    if resolved and resolved.status == "resolved" and resolved.value:
        return resolved.value
    return SCHEMA_PLACEHOLDERS[name]


def _evidence_channel(candidate: EvidenceCandidate) -> str:
    if candidate.source_type not in {"tesseract", "rapidocr"}:
        return "native"
    if (
        candidate.extraction_method
        in {"biometric_flag_dual_preprocess", "fee_status_dual_preprocess"}
        or any(
            warning.startswith("ocr_variant:")
            for warning in candidate.warnings
        )
    ):
        return "targeted_ocr"
    return "generic_ocr"


def _candidate_provenance(
    candidate: EvidenceCandidate,
    *,
    active_case_id: str,
    page_case_ids: dict[int, set[str]],
) -> dict[str, object]:
    visible_case_ids = sorted(page_case_ids.get(candidate.page_index, set()))
    return {
        "value": candidate.normalized_value,
        "raw_value": candidate.raw_value,
        "extraction_method": candidate.extraction_method,
        "source_type": candidate.source_type,
        "evidence_channel": _evidence_channel(candidate),
        "document_type": candidate.document_type,
        "page": candidate.page_index + 1,
        "visible_case_ids": visible_case_ids,
        "candidate_case_id": candidate.case_id,
        "active_case_linked": candidate.case_id == active_case_id,
        "active_case_linked_exactly": (
            candidate.case_id == active_case_id
            and visible_case_ids == [active_case_id]
        ),
        "trust_tier": candidate.trust_tier,
        "extraction_confidence": candidate.extraction_confidence,
        "visible": candidate.visible,
        "warnings": list(candidate.warnings),
    }


def _field_provenance(
    fields: dict[str, ResolvedField],
    candidates: list[EvidenceCandidate],
    *,
    active_case_id: str,
) -> dict[str, object]:
    page_case_ids: dict[int, set[str]] = {}
    for candidate in candidates:
        if (
            candidate.field == "case_id"
            and candidate.visible
            and candidate.trust_tier > 0
            and candidate.normalized_value
        ):
            page_case_ids.setdefault(candidate.page_index, set()).add(
                candidate.normalized_value
            )

    result: dict[str, object] = {}
    for name, resolved in fields.items():
        chosen = (
            _candidate_provenance(
                resolved.chosen,
                active_case_id=active_case_id,
                page_case_ids=page_case_ids,
            )
            if resolved.chosen is not None
            else None
        )
        alternatives = [
            _candidate_provenance(
                candidate,
                active_case_id=active_case_id,
                page_case_ids=page_case_ids,
            )
            for candidate in resolved.alternatives
        ]
        result[name] = {
            "status": resolved.status,
            "value": resolved.value,
            "confidence": resolved.confidence,
            "reasons": list(resolved.reasons),
            "chosen": chosen,
            "alternatives": alternatives,
            "conflicting_values": sorted(
                {
                    candidate.normalized_value
                    for candidate in resolved.alternatives
                    if (
                        candidate.normalized_value is not None
                        and candidate.normalized_value != resolved.value
                    )
                }
            ),
        }
    return result


def process_pdf(pdf_path: Path) -> tuple[CasePrediction | None, dict[str, object]]:
    started = time.perf_counter()
    spans, pages, backend = extract_document_spans(pdf_path, prefer_liteparse=True)
    LOGGER.info("parsed %s with %s (%d spans, %d pages)", pdf_path.name, backend, len(spans), len(pages))

    pages_needing_ocr = 0
    for page in pages:
        page_native = [s for s in spans if s.page_index == page.page_index and s.is_visible]
        visible_text = " ".join(span.text for span in page_native)
        if page_needs_ocr(page, visible_text):
            pages_needing_ocr += 1

    ocr_spans = maybe_ocr_pages(pdf_path, pages, spans)
    used_ocr = bool(ocr_spans)
    all_spans = list(spans) + list(ocr_spans)

    candidates = extract_field_candidates(all_spans)
    pixel_visibility = verify_critical_pixel_visibility(
        pdf_path,
        all_spans,
        candidates,
    )
    all_spans = pixel_visibility.spans
    candidates = pixel_visibility.candidates
    preliminary_case = resolve_fields(candidates)["case_id"]
    base_fee = resolve_fields(candidates)["fee_status"]
    targeted_fee_candidates = []
    targeted_fee_pages: list[int] = []
    if (
        preliminary_case.status == "resolved"
        and preliminary_case.value
        and base_fee.status != "resolved"
    ):
        targeted_fee_pages = fee_receipt_context_pages(all_spans)
        for page_index in targeted_fee_pages:
            png = render_page_png(pdf_path, page_index, dpi=300)
            agreed = extract_agreed_fee_candidate(
                fee_row_ocr_variants(
                    png,
                    page_index=page_index,
                ),
                png_bytes=png,
                active_case_id=preliminary_case.value,
                page_case_ids=fee_case_ids_on_page(
                    all_spans,
                    page_index=page_index,
                ),
            )
            if agreed is not None:
                targeted_fee_candidates.append(agreed)
        candidates.extend(targeted_fee_candidates)
    base_risk = resolve_fields(candidates)["risk_flags"]
    targeted_risk_candidates = []
    targeted_risk_pages: list[int] = []
    risk_v4_enabled = os.environ.get("MIB_ENABLE_RISK_OCR_V4", "0") == "1"
    risk_v4_result = None
    if (
        preliminary_case.status == "resolved"
        and preliminary_case.value
        and base_risk.status != "resolved"
    ):
        if risk_v4_enabled:
            risk_v4_result = run_risk_ocr_v4(
                pdf_path,
                active_case_id=preliminary_case.value,
                all_spans=all_spans,
                page_count=len(pages),
                base_risk_resolved=base_risk.status == "resolved",
            )
            if risk_v4_result.candidate is not None:
                targeted_risk_candidates.append(risk_v4_result.candidate)
        else:
            targeted_risk_pages = biometric_context_pages(all_spans)
            for page_index in targeted_risk_pages:
                png = render_page_png(pdf_path, page_index, dpi=300)
                agreed = extract_agreed_risk_candidate(
                    risk_row_ocr_variants(
                        png,
                        page_index=page_index,
                    ),
                    active_case_id=preliminary_case.value,
                    page_case_ids=risk_case_ids_on_page(
                        all_spans,
                        page_index=page_index,
                    ),
                )
                if agreed is not None:
                    targeted_risk_candidates.append(agreed)
        candidates.extend(targeted_risk_candidates)
    if preliminary_case.status == "resolved" and preliminary_case.value:
        candidates = link_candidates_to_active_case(candidates, preliminary_case.value)
    fields = resolve_fields(candidates)

    case_field = fields.get("case_id")
    manual_note_ocr_spans = []
    if case_field is not None and case_field.status == "resolved" and case_field.value:
        manual_note_ocr_spans = maybe_ocr_manual_note_pages(
            pdf_path,
            pages,
            list(ocr_spans),
        )
    adjudication_spans = all_spans + manual_note_ocr_spans
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    diagnostics: dict[str, object] = {
        "pdf_name": pdf_path.name,
        "backend": backend,
        "page_count": len(pages),
        "native_span_count": len(spans),
        "ocr_span_count": len(ocr_spans),
        "manual_note_ocr_span_count": len(manual_note_ocr_spans),
        "pages_needing_ocr": pages_needing_ocr,
        "targeted_fee_candidate_count": len(targeted_fee_candidates),
        "targeted_fee_pages": [page_index + 1 for page_index in targeted_fee_pages],
        "targeted_risk_candidate_count": len(targeted_risk_candidates),
        "targeted_risk_pages": [page_index + 1 for page_index in targeted_risk_pages],
        "used_ocr": used_ocr,
        "elapsed_ms": round(elapsed_ms, 3),
        "field_status": {name: fields[name].status for name in fields},
        "pixel_visibility": {
            "checked_applicant_candidates": (
                pixel_visibility.checked_applicant_candidates
            ),
            "rejected_applicant_candidates": (
                pixel_visibility.rejected_applicant_candidates
            ),
            "checked_adjudication_spans": (
                pixel_visibility.checked_adjudication_spans
            ),
            "rejected_adjudication_spans": (
                pixel_visibility.rejected_adjudication_spans
            ),
            "render_failures": pixel_visibility.render_failures,
        },
        "omitted": False,
        "error": None,
    }
    if risk_v4_enabled:
        diagnostics.update(
            {
                "risk_ocr_v4_enabled": True,
                "risk_ocr_engine": os.environ.get("MIB_RISK_OCR_ENGINE", "ensemble"),
                "risk_explicit_none_enabled": os.environ.get("MIB_RISK_ALLOW_EXPLICIT_NONE", "0") == "1",
                "risk_screened_pages": risk_v4_result.screened_pages if risk_v4_result else 0,
                "risk_full_ocr_pages": risk_v4_result.full_ocr_pages if risk_v4_result else 0,
                "risk_ocr_reading_count": len(risk_v4_result.readings) if risk_v4_result else 0,
                "risk_ocr_candidate_count": 1 if risk_v4_result and risk_v4_result.candidate else 0,
                "risk_ocr_accepted_value": risk_v4_result.candidate.normalized_value if risk_v4_result and risk_v4_result.candidate else None,
                "risk_ocr_support_pattern": risk_v4_result.candidate.extraction_method if risk_v4_result and risk_v4_result.candidate else None,
                "risk_ocr_rejection_counts_by_reason": risk_v4_result.rejection_reasons if risk_v4_result else {},
                "risk_ocr_elapsed_ms": risk_v4_result.elapsed_ms if risk_v4_result else 0.0,
            }
        )

    if case_field is None or case_field.status != "resolved" or not case_field.value:
        LOGGER.warning("omitting %s: no trusted visible case_id", pdf_path.name)
        diagnostics["omitted"] = True
        diagnostics["omit_reason"] = "no_trusted_case_id"
        return None, diagnostics

    adjudication_candidates = extract_adjudication_evidence(
        adjudication_spans,
        active_case_id=case_field.value,
    )
    adjudication_evidence = resolve_adjudication_evidence(adjudication_candidates)
    adjudication = adjudicate(fields, adjudication_evidence)
    confidence = score_confidence(adjudication, fields, used_ocr=used_ocr)
    uncertain_sponsor_pages = unresolved_sponsor_letter_pages(
        pages, list(spans), list(ocr_spans), fields
    )
    unreadable_critical = critical_unreadable_fields(all_spans)
    receipt_evidence = extract_packet_receipt_date(
        all_spans,
        active_case_id=case_field.value,
    )
    stale_arrival_risk = potentially_stale_arrival(fields, receipt_evidence)
    stale_arrival_denial = stale_arrival_denial_supported(
        fields,
        receipt_evidence,
    )

    # Guard: never emit APPROVED when critical evidence is unresolved.
    critical_unresolved = any(
        fields[name].status != "resolved"
        for name in ("risk_flags", "fee_status", "visa_class", "arrival_date")
    )
    has_manual_finding = any(
        rule.startswith("MANUAL_FINDING:") for rule in adjudication.triggered_rules
    )
    purpose_field = fields.get("declared_purpose")
    purpose_is_ocr_spatial_only = bool(
        purpose_field
        and purpose_field.chosen
        and purpose_field.chosen.source_type in {"tesseract", "rapidocr"}
        and purpose_field.chosen.extraction_method.startswith("spatial_")
    )
    if (
        adjudication.decision != "DENIED"
        and stale_arrival_denial
        and not has_manual_finding
    ):
        adjudication.decision = "DENIED"
        adjudication.triggered_rules.append("STALE_ARRIVAL_DENY")
        confidence = max(confidence, 0.82)
    if (
        adjudication.decision == "APPROVED"
        and purpose_is_ocr_spatial_only
        and not has_manual_finding
    ):
        adjudication.decision = "NEEDS_REVIEW"
        adjudication.triggered_rules.append("OCR_PURPOSE_APPROVAL_GUARD")
        adjudication.blocking_unknowns.append(
            "declared_purpose:ocr_spatial_requires_review"
        )
        confidence = min(confidence, 0.55)
    if (
        adjudication.decision == "APPROVED"
        and critical_unresolved
        and not has_manual_finding
    ):
        adjudication.decision = "NEEDS_REVIEW"
        adjudication.triggered_rules.append("CATASTROPHIC_APPROVAL_GUARD")
        confidence = min(confidence, 0.55)
    if (
        adjudication.decision == "APPROVED"
        and uncertain_sponsor_pages
        and not has_manual_finding
    ):
        adjudication.decision = "NEEDS_REVIEW"
        adjudication.triggered_rules.append("UNRESOLVED_SPONSOR_LETTER_GUARD")
        adjudication.blocking_unknowns.append(
            "unresolved_sponsor_letter_pages:"
            + ",".join(str(page_index + 1) for page_index in uncertain_sponsor_pages)
        )
        confidence = min(confidence, 0.55)
    if (
        adjudication.decision == "APPROVED"
        and unreadable_critical
        and not has_manual_finding
    ):
        adjudication.decision = "NEEDS_REVIEW"
        adjudication.triggered_rules.append("EXPLICIT_UNREADABLE_CRITICAL_GUARD")
        adjudication.blocking_unknowns.extend(
            f"{field}:explicitly_unreadable" for field in unreadable_critical
        )
        confidence = min(confidence, 0.55)
    if (
        adjudication.decision == "APPROVED"
        and stale_arrival_risk
        and not has_manual_finding
    ):
        adjudication.decision = "NEEDS_REVIEW"
        adjudication.triggered_rules.append("POTENTIALLY_STALE_ARRIVAL_GUARD")
        adjudication.blocking_unknowns.append(
            "arrival_date:potentially_stale_without_packet_receipt"
        )
        confidence = min(confidence, 0.55)

    confidence = calibrate_confidence(adjudication)

    # Emission-only repairs. Adjudication is already final above, so a repaired
    # value can never create, remove, or soften a decision.
    emitted, applied_repairs = repair_emitted_fields(
        {
            name: _field_value(fields, name)
            for name in (
                "applicant_name",
                "species_code",
                "home_world",
                "visa_class",
                "sponsor_id",
                "arrival_date",
                "declared_purpose",
                "risk_flags",
                "fee_status",
            )
        },
        list(spans),
    )

    prediction = CasePrediction(
        case_id=case_field.value,
        applicant_name=emitted["applicant_name"],
        species_code=emitted["species_code"],
        home_world=emitted["home_world"],
        visa_class=emitted["visa_class"],
        sponsor_id=emitted["sponsor_id"],
        arrival_date=emitted["arrival_date"],
        declared_purpose=emitted["declared_purpose"],
        risk_flags=emitted["risk_flags"],
        fee_status=emitted["fee_status"],
        adjudication=adjudication.decision,
        confidence=confidence,
    )
    diagnostics["applied_field_repairs"] = applied_repairs
    diagnostics["case_id"] = prediction.case_id
    diagnostics["field_provenance"] = _field_provenance(
        fields,
        candidates,
        active_case_id=case_field.value,
    )
    diagnostics["adjudication"] = prediction.adjudication
    diagnostics["triggered_rules"] = list(adjudication.triggered_rules)
    diagnostics["blocking_unknowns"] = list(adjudication.blocking_unknowns)
    diagnostics["contradictions"] = list(adjudication.contradictions)
    diagnostics["adjudication_evidence_status"] = adjudication_evidence.status
    diagnostics["adjudication_evidence_source"] = (
        adjudication_evidence.chosen.source_type
        if adjudication_evidence.chosen is not None
        else None
    )
    verified_revocations = verified_revoked_sponsor_ids(adjudication_candidates)
    sponsor_provenance_strong, sponsor_provenance = strong_sponsor_provenance(
        fields.get("sponsor_id"),
        active_case_id=case_field.value,
    )
    diagnostics["verified_revoked_sponsor_ids"] = sorted(verified_revocations)
    diagnostics["sponsor_provenance_strong"] = sponsor_provenance_strong
    diagnostics["sponsor_provenance"] = sponsor_provenance
    diagnostics["unresolved_sponsor_letter_pages"] = [
        page_index + 1 for page_index in uncertain_sponsor_pages
    ]
    diagnostics["explicit_unreadable_critical_fields"] = unreadable_critical
    diagnostics["potentially_stale_arrival"] = stale_arrival_risk
    diagnostics["stale_arrival_denial_supported"] = stale_arrival_denial
    diagnostics["packet_receipt_date"] = (
        receipt_evidence.value.isoformat() if receipt_evidence else None
    )
    diagnostics["packet_receipt_source"] = (
        receipt_evidence.source_type if receipt_evidence else None
    )
    diagnostics["confidence_pathway"] = confidence_pathway(adjudication)
    return prediction, diagnostics


def _failed_pdf_diagnostics(pdf_path: Path, exc: Exception) -> dict[str, object]:
    LOGGER.error("failed processing %s: %s", pdf_path.name, exc)
    LOGGER.debug(traceback.format_exc())
    return {
        "pdf_name": pdf_path.name,
        "omitted": True,
        "omit_reason": "exception",
        "error": str(exc),
        "used_ocr": False,
        "elapsed_ms": None,
    }


def _process_pdf_safely(
    pdf_path: Path,
) -> tuple[CasePrediction | None, dict[str, object]]:
    try:
        return process_pdf(pdf_path)
    except Exception as exc:  # noqa: BLE001 - continue past broken PDFs
        return None, _failed_pdf_diagnostics(pdf_path, exc)


def _resolve_worker_count(workers: int | None) -> int:
    if workers is not None:
        resolved = workers
    else:
        raw = os.environ.get("MIB_WORKERS", str(DEFAULT_WORKERS))
        try:
            resolved = int(raw)
        except ValueError as exc:
            raise ValueError(f"MIB_WORKERS must be a positive integer, got {raw!r}") from exc
    if resolved < 1:
        raise ValueError(f"worker count must be at least 1, got {resolved}")
    return resolved


def _configured_imputation_fields() -> tuple[str, ...] | None:
    raw = os.environ.get("MIB_STATUS_AWARE_IMPUTATION_FIELDS", "").strip()
    if not raw:
        return None
    return tuple(field.strip() for field in raw.split(",") if field.strip())


def _apply_status_aware_imputation(
    predictions: list[CasePrediction],
    diagnostics_rows: list[dict[str, object]],
) -> None:
    diagnostics_by_case = {
        str(row["case_id"]): row
        for row in diagnostics_rows
        if row.get("case_id")
    }
    enabled_fields = _configured_imputation_fields()
    for prediction in predictions:
        diagnostics = diagnostics_by_case.get(prediction.case_id)
        if diagnostics is None:
            continue
        values = {
            name: str(getattr(prediction, name))
            for name in (
                "applicant_name",
                "species_code",
                "home_world",
                "visa_class",
                "sponsor_id",
                "arrival_date",
                "declared_purpose",
                "risk_flags",
                "fee_status",
            )
        }
        field_status = diagnostics.get("field_status", {})
        if not isinstance(field_status, dict):
            field_status = {}
        repairs = diagnostics.get("applied_field_repairs", [])
        if not isinstance(repairs, list):
            repairs = []
        emitted, applied = impute_unresolved_emission(
            values,
            {str(name): str(status) for name, status in field_status.items()},
            repairs,
            prediction.adjudication,
            enabled_fields=enabled_fields,
        )
        for name, value in emitted.items():
            if hasattr(prediction, name):
                setattr(prediction, name, value)
        diagnostics["status_aware_imputation_enabled"] = True
        diagnostics["status_aware_imputation_fields"] = (
            list(enabled_fields) if enabled_fields is not None else "all_allowed"
        )
        diagnostics["applied_field_imputations"] = applied


def run_pipeline(
    input_pdf_dir: str | Path,
    output_predictions_path: str | Path,
    *,
    workers: int | None = None,
) -> int:
    pdfs = discover_pdfs(input_pdf_dir)
    LOGGER.info("discovered %d PDFs in %s", len(pdfs), input_pdf_dir)
    worker_count = _resolve_worker_count(workers)
    LOGGER.info("processing with %d worker(s)", worker_count)
    if worker_count > 1:
        # Tesseract may otherwise create several OpenMP threads per worker,
        # oversubscribing the container and making parallel runs slower.
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")

    diagnostics_path = os.environ.get("MIB_DIAGNOSTICS_PATH")
    diagnostics_rows: list[dict[str, object]] = []

    predictions: list[CasePrediction] = []
    if worker_count == 1:
        results = map(_process_pdf_safely, pdfs)
        for prediction, diagnostics in results:
            diagnostics_rows.append(diagnostics)
            if prediction is not None:
                predictions.append(prediction)
    else:
        # executor.map preserves the sorted input order, so diagnostics,
        # de-duplication, and output remain deterministic across worker counts.
        executor: ProcessPoolExecutor | None = None
        try:
            executor = ProcessPoolExecutor(max_workers=worker_count)
        except PermissionError:
            LOGGER.warning(
                "process workers are unavailable in this sandbox; falling back to 1 worker"
            )
            results = map(_process_pdf_safely, pdfs)
        else:
            results = executor.map(_process_pdf_safely, pdfs)
        try:
            for prediction, diagnostics in results:
                diagnostics_rows.append(diagnostics)
                if prediction is not None:
                    predictions.append(prediction)
        finally:
            if executor is not None:
                executor.shutdown()

    # Deterministic de-dupe by case_id (first wins in sorted PDF order).
    unique: dict[str, CasePrediction] = {}
    for prediction in predictions:
        unique.setdefault(prediction.case_id, prediction)

    verified_revocations = {
        sponsor_id
        for row in diagnostics_rows
        for sponsor_id in row.get("verified_revoked_sponsor_ids", [])
        if isinstance(sponsor_id, str)
    }
    changed = apply_discovered_revocations(
        list(unique.values()),
        diagnostics_rows,
        verified_revocations,
    )
    LOGGER.info(
        "discovered %d revoked sponsor(s); applied %d guarded denial(s)",
        len(verified_revocations),
        changed,
    )

    # The five-field candidate passed independent and combined P3 gates.  Keep
    # an explicit opt-out for baseline reproduction and safety comparison.
    if os.environ.get("MIB_ENABLE_STATUS_AWARE_IMPUTATION", "1") == "1":
        # This is deliberately the final emission pass: discovered policy
        # decisions and their confidence are already applied above.
        _apply_status_aware_imputation(list(unique.values()), diagnostics_rows)

    write_predictions_jsonl(output_predictions_path, list(unique.values()))
    LOGGER.info("wrote %d predictions to %s", len(unique), output_predictions_path)

    if diagnostics_path:
        out = Path(diagnostics_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for row in diagnostics_rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        LOGGER.info("wrote %d diagnostics rows to %s", len(diagnostics_rows), out)

    return 0
