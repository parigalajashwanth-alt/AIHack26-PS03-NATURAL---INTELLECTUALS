"""End-to-end CPU KYC document processing pipeline and annotated image rendering."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .audit import AuditStore
from .classifier import HybridDocumentClassifier
from .config import Settings, get_settings
from .extractor import HybridFieldExtractor
from .ocr import extract_telugu_fields, run_ocr
from .pii_masking import configure_masked_logger, mask_text_pii
from .preprocess import preprocess_document
from .schemas import DocumentResult, ExtractedField, TimingsMs
from .validator import validate_document_fields


def render_annotated_document(
    img_bgr: np.ndarray,
    fields: dict[str, ExtractedField],
    telugu_fields: list[dict[str, object]] | None = None,
    highlight_field: str | None = None,
) -> np.ndarray:
    """Draw color-coded bounding boxes and masked labels highlighting low-confidence fields."""
    canvas = img_bgr.copy()
    overlay = img_bgr.copy()

    for fname, field in fields.items():
        if not field.bbox:
            continue
        x1, y1, x2, y2 = field.bbox
        is_target = highlight_field == fname
        if field.needs_review or is_target:
            color = (0, 60, 230)  # Red-orange highlight for review/flagged regions
            thickness = 4 if is_target else 3
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        else:
            color = (40, 165, 65)  # Green for confident validated fields
            thickness = 2

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label_val = field.masked_value or "<missing>"
        if len(label_val) > 26:
            label_val = label_val[:23] + "..."
        tag = f"{fname.upper()} ({field.confidence:.2f}): {label_val}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(tag, font, 0.5, 1)
        ty1 = max(0, y1 - th - 10)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 10, ty1 + th + 8), color, -1)
        cv2.putText(canvas, tag, (x1 + 5, ty1 + th + 3), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if telugu_fields:
        for tf in telugu_fields:
            bbox = tf.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (200, 120, 0), 2)

    return cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0)


class KYCPipeline:
    """CPU-only Intelligent KYC Document Processing orchestrator."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.logger = configure_masked_logger("kyc_doc", log_file=self.settings.app_log_path)
        self.classifier = HybridDocumentClassifier(self.settings.model_dir / "doc_classifier.joblib")
        self.extractor = HybridFieldExtractor(self.settings.model_dir / "field_ranker.joblib")
        self.audit_store = AuditStore(self.settings.audit_db_path, self.settings.audit_log_path)
        self.artifact_dir = self.settings.data_dir / "audit" / "artifacts"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def process_document(
        self,
        source: str | Path | bytes | np.ndarray,
        filename: str = "upload.png",
        persist: bool = True,
    ) -> DocumentResult:
        """Run preprocessing, OCR, classification, extraction, validation, and routing."""
        t0 = time.perf_counter()
        doc_id = f"KYC-{uuid.uuid4().hex[:10].upper()}"

        # 1. Preprocess (deskew + blur sharpening)
        tp0 = time.perf_counter()
        clean_img, quality = preprocess_document(
            source,
            min_blur_variance=self.settings.min_blur_variance,
            max_skew_degrees=self.settings.max_skew_degrees,
        )
        preprocess_ms = (time.perf_counter() - tp0) * 1000.0

        # 2. CPU OCR
        to0 = time.perf_counter()
        tokens, engine_used = run_ocr(
            clean_img,
            engine=self.settings.ocr_engine,
            enable_telugu=self.settings.enable_telugu_ocr,
        )
        ocr_ms = (time.perf_counter() - to0) * 1000.0

        # 3. Document Classification
        tc0 = time.perf_counter()
        doc_type, doc_type_conf = self.classifier.predict(tokens, quality.image_width, quality.image_height)
        classify_ms = (time.perf_counter() - tc0) * 1000.0

        # 4. Field Extraction (English + optional Telugu stretch)
        te0 = time.perf_counter()
        fields = self.extractor.extract(tokens, doc_type, quality.image_width, quality.image_height)
        telugu_fields = extract_telugu_fields(tokens)
        extract_ms = (time.perf_counter() - te0) * 1000.0

        # 5. Validation & Confidence Gate
        tv0 = time.perf_counter()
        val_passed, val_issues, review_reasons = validate_document_fields(
            doc_type=doc_type,
            fields=fields,
            confidence_threshold=self.settings.confidence_threshold,
            is_blurry=quality.is_blurry,
        )
        validate_ms = (time.perf_counter() - tv0) * 1000.0

        needs_review = (not val_passed) or any(f.needs_review for f in fields.values()) or (doc_type_conf < 0.55)
        if doc_type_conf < 0.55:
            review_reasons.append(f"Low document classification confidence ({doc_type_conf:.2f})")
        status = "NEEDS_REVIEW" if needs_review else "AUTO_APPROVED"

        total_ms = (time.perf_counter() - t0) * 1000.0
        timings = TimingsMs(
            preprocess_ms=round(preprocess_ms, 2),
            ocr_ms=round(ocr_ms, 2),
            classify_ms=round(classify_ms, 2),
            extract_ms=round(extract_ms, 2),
            validate_ms=round(validate_ms, 2),
            total_ms=round(total_ms, 2),
        )

        raw_preview = " | ".join(t.text for t in tokens[:25])
        clean_path: str | None = None
        annotated_path: str | None = None
        if persist:
            clean_file = self.artifact_dir / f"{doc_id}_clean.png"
            ann_file = self.artifact_dir / f"{doc_id}_annotated.png"
            cv2.imwrite(str(clean_file), clean_img)
            annotated = render_annotated_document(clean_img, fields, telugu_fields=telugu_fields)
            cv2.imwrite(str(ann_file), annotated)
            clean_path = str(clean_file)
            annotated_path = str(ann_file)

        result = DocumentResult(
            doc_id=doc_id,
            filename=filename,
            created_at_utc=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            doc_type=doc_type,
            doc_type_confidence=doc_type_conf,
            status=status,
            fields=fields,
            telugu_fields=telugu_fields,
            validation_passed=val_passed,
            validation_issues=val_issues,
            review_reasons=review_reasons,
            quality_metrics=quality,
            timings_ms=timings,
            ocr_token_count=len(tokens),
            ocr_engine_used=engine_used,
            raw_ocr_preview_masked=mask_text_pii(raw_preview),
            image_path=clean_path,
            annotated_image_path=annotated_path,
        )

        if persist:
            saved = self.audit_store.save_document(result)
            self.logger.info(
                "Processed doc_id=%s file=%s type=%s status=%s id=%s total_ms=%.1f",
                saved.doc_id,
                saved.filename,
                saved.doc_type,
                saved.status,
                saved.fields["id_number"].masked_value or "<none>",
                saved.timings_ms.total_ms,
            )
            return saved

        return result
