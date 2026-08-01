from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

CoordinateSpace = Literal["pdf_points", "render_pixels"]
SpanSource = Literal["native_pdf", "tesseract", "rapidocr", "liteparse"]
FieldStatus = Literal[
    "resolved",
    "missing",
    "untrusted_only",
    "conflicting",
    "illegible",
]
AdjudicationDecision = Literal["APPROVED", "DENIED", "NEEDS_REVIEW"]
AdjudicationEvidenceStatus = Literal["resolved", "missing", "conflicting"]


@dataclass(frozen=True)
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float
    coordinate_space: CoordinateSpace = "pdf_points"

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def intersects(self, other: BoundingBox) -> bool:
        return not (
            self.x1 < other.x0
            or other.x1 < self.x0
            or self.y1 < other.y0
            or other.y1 < self.y0
        )


@dataclass(frozen=True)
class TextSpan:
    text: str
    page_index: int
    bbox: BoundingBox
    source: SpanSource
    confidence: float | None
    is_visible: bool
    visibility_reasons: tuple[str, ...] = ()
    font_size: float | None = None
    color: int | None = None


@dataclass
class PageManifest:
    page_index: int
    width: float
    height: float
    rotation: int
    crop_box: BoundingBox
    native_span_count: int
    visible_native_char_count: int
    image_count: int
    likely_scanned: bool
    quality_score: float = 1.0


@dataclass(frozen=True)
class EvidenceCandidate:
    field: str
    raw_value: str
    normalized_value: str | None
    case_id: str | None
    applicant_id: str | None
    page_index: int
    bbox: BoundingBox | None
    document_type: str
    source_type: str
    trust_tier: int
    extraction_method: str
    extraction_confidence: float
    visible: bool
    supporting_text: str
    warnings: tuple[str, ...] = ()


@dataclass
class ResolvedField:
    field: str
    value: str | None
    chosen: EvidenceCandidate | None
    alternatives: list[EvidenceCandidate] = field(default_factory=list)
    status: FieldStatus = "missing"
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AdjudicationEvidence:
    decision: AdjudicationDecision
    case_id: str | None
    page_index: int
    bbox: BoundingBox | None
    source_type: SpanSource
    trust_tier: int
    extraction_confidence: float
    visible: bool
    supporting_text: str
    reason: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass
class ResolvedAdjudicationEvidence:
    decision: AdjudicationDecision | None
    chosen: AdjudicationEvidence | None
    alternatives: list[AdjudicationEvidence] = field(default_factory=list)
    status: AdjudicationEvidenceStatus = "missing"
    reasons: list[str] = field(default_factory=list)


@dataclass
class AdjudicationResult:
    decision: AdjudicationDecision
    confidence: float
    triggered_rules: list[str] = field(default_factory=list)
    blocking_unknowns: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    catastrophic_risk_checks: dict[str, bool | None] = field(default_factory=dict)


@dataclass
class CasePrediction:
    case_id: str
    applicant_name: str
    species_code: str
    home_world: str
    visa_class: str
    sponsor_id: str
    arrival_date: str
    declared_purpose: str
    risk_flags: str
    fee_status: str
    adjudication: AdjudicationDecision
    confidence: float

    def to_dict(self) -> dict[str, str | float]:
        return {
            "case_id": self.case_id,
            "applicant_name": self.applicant_name,
            "species_code": self.species_code,
            "home_world": self.home_world,
            "visa_class": self.visa_class,
            "sponsor_id": self.sponsor_id,
            "arrival_date": self.arrival_date,
            "declared_purpose": self.declared_purpose,
            "risk_flags": self.risk_flags,
            "fee_status": self.fee_status,
            "adjudication": self.adjudication,
            "confidence": float(self.confidence),
        }
