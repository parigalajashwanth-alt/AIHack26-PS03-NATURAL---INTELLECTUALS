"""Pydantic schemas for KYC document classification, extraction, validation, and review."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocumentType = Literal["form", "receipt", "id_card", "letter"]
DocumentStatus = Literal["AUTO_APPROVED", "NEEDS_REVIEW", "APPROVED", "REJECTED"]
CORE_FIELDS: tuple[str, ...] = ("name", "date", "id_number", "address")


class OCRToken(BaseModel):
    """Single OCR line or token with pixel bounding box and confidence."""

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[int] = Field(min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    line_id: int = 0
    script: Literal["latin", "telugu", "mixed"] = "latin"


class ExtractedField(BaseModel):
    """Structured extracted field with confidence, bounding box, and masked view."""

    field_name: str
    value: str | None = None
    masked_value: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    bbox: list[int] | None = None
    source: str = "hybrid_ml_spatial"
    needs_review: bool = False
    reason: str | None = None


class ValidationIssue(BaseModel):
    """Single rule validation failure or warning."""

    rule_id: str
    severity: Literal["error", "warning"]
    field_name: str | None = None
    message: str


class QualityMetrics(BaseModel):
    """Image quality and geometric preprocessing diagnostics."""

    skew_angle_deg: float = 0.0
    deskewed: bool = False
    blur_variance: float = 0.0
    is_blurry: bool = False
    sharpened: bool = False
    image_width: int = 0
    image_height: int = 0


class TimingsMs(BaseModel):
    """Stage-level CPU latency breakdown in milliseconds."""

    preprocess_ms: float = 0.0
    ocr_ms: float = 0.0
    classify_ms: float = 0.0
    extract_ms: float = 0.0
    validate_ms: float = 0.0
    total_ms: float = 0.0


class DocumentResult(BaseModel):
    """Full end-to-end KYC pipeline result for a single document page."""

    doc_id: str
    filename: str
    created_at_utc: str
    doc_type: DocumentType
    doc_type_confidence: float = Field(ge=0.0, le=1.0)
    status: DocumentStatus
    fields: dict[str, ExtractedField]
    telugu_fields: list[dict[str, object]] = Field(default_factory=list)
    validation_passed: bool
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    review_reasons: list[str] = Field(default_factory=list)
    quality_metrics: QualityMetrics
    timings_ms: TimingsMs
    ocr_token_count: int = 0
    ocr_engine_used: str = "rapidocr"
    raw_ocr_preview_masked: str = ""
    image_path: str | None = None
    annotated_image_path: str | None = None


class ReviewSubmission(BaseModel):
    """Payload submitted by a human reviewer in the review queue."""

    reviewer_id: str = Field(min_length=1, max_length=64)
    action: Literal["APPROVE", "REJECT"] = "APPROVE"
    corrections: dict[str, str] = Field(default_factory=dict)
    reason: str = Field(default="Verified against highlighted document region.", max_length=500)


class AuditEvent(BaseModel):
    """Immutable audit log record for every reviewer correction or decision."""

    event_id: str
    timestamp_utc: str
    doc_id: str
    reviewer_id: str
    action: str
    field_name: str
    old_value_masked: str
    new_value_masked: str
    reason: str
