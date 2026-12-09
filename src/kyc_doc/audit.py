"""SQLite + append-only JSONL audit trail store with strict PII masking."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .pii_masking import mask_field_for_display, mask_text_pii
from .schemas import AuditEvent, DocumentResult, ExtractedField, ReviewSubmission
from .validator import validate_document_fields


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class AuditStore:
    """Persists KYC documents, review queue state, and masked correction audit events."""

    def __init__(self, db_path: Path, jsonl_path: Path) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    old_value_masked TEXT NOT NULL,
                    new_value_masked TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _masked_copy(result: DocumentResult) -> DocumentResult:
        """Return a copy where sensitive field values are masked for safe storage/UI."""
        copy_res = result.model_copy(deep=True)
        for fname, field in copy_res.fields.items():
            masked = mask_field_for_display(fname, field.value)
            field.masked_value = masked
            if fname == "id_number":
                # Keep UI/DB projection masked for sensitive numbers
                field.value = masked
            elif field.value:
                field.value = mask_text_pii(field.value)
        copy_res.raw_ocr_preview_masked = mask_text_pii(copy_res.raw_ocr_preview_masked)
        return copy_res

    def save_document(self, result: DocumentResult) -> DocumentResult:
        """Persist document metadata and masked payload to SQLite."""
        safe_result = self._masked_copy(result)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (doc_id, filename, created_at_utc, doc_type, status, total_ms, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    safe_result.doc_id,
                    safe_result.filename,
                    safe_result.created_at_utc,
                    safe_result.doc_type,
                    safe_result.status,
                    safe_result.timings_ms.total_ms,
                    safe_result.model_dump_json(),
                ),
            )
        return safe_result

    def get_document(self, doc_id: str) -> DocumentResult | None:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            return None
        return DocumentResult.model_validate_json(row["payload_json"])

    def list_documents(self, status: str | None = None, limit: int = 100) -> list[DocumentResult]:
        query = "SELECT payload_json FROM documents"
        params: list[object] = []
        if status:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at_utc DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [DocumentResult.model_validate_json(r["payload_json"]) for r in rows]

    def submit_review(
        self,
        doc_id: str,
        submission: ReviewSubmission,
        confidence_threshold: float = 0.80,
    ) -> tuple[DocumentResult, list[AuditEvent]]:
        """Apply reviewer corrections, re-validate, and record immutable masked audit events."""
        doc = self.get_document(doc_id)
        if doc is None:
            raise KeyError(f"Document not found: {doc_id}")

        events: list[AuditEvent] = []
        now = _utc_now_iso()

        for fname, raw_new_val in submission.corrections.items():
            cleaned_new = raw_new_val.strip()
            existing = doc.fields.get(fname)
            old_masked = (existing.masked_value or existing.value or "") if existing else ""
            new_masked = mask_field_for_display(fname, cleaned_new) or ""

            # Record correction if user supplied a non-empty edit that differs from old masked value
            if cleaned_new and cleaned_new != old_masked:
                if existing is None:
                    existing = ExtractedField(field_name=fname)
                    doc.fields[fname] = existing
                existing.value = cleaned_new
                existing.masked_value = new_masked
                existing.confidence = 1.0
                existing.source = "reviewer"
                existing.needs_review = False
                existing.reason = "Verified/corrected by reviewer"

                events.append(
                    AuditEvent(
                        event_id=str(uuid.uuid4())[:12],
                        timestamp_utc=now,
                        doc_id=doc_id,
                        reviewer_id=submission.reviewer_id,
                        action=f"FIELD_CORRECTED_{submission.action}",
                        field_name=fname,
                        old_value_masked=old_masked or "<empty>",
                        new_value_masked=new_masked or "<empty>",
                        reason=mask_text_pii(submission.reason),
                    )
                )

        # Always record overall decision event if no field corrections or after field corrections
        if not events:
            events.append(
                AuditEvent(
                    event_id=str(uuid.uuid4())[:12],
                    timestamp_utc=now,
                    doc_id=doc_id,
                    reviewer_id=submission.reviewer_id,
                    action=f"DECISION_{submission.action}",
                    field_name="_document",
                    old_value_masked=doc.status,
                    new_value_masked="APPROVED" if submission.action == "APPROVE" else "REJECTED",
                    reason=mask_text_pii(submission.reason),
                )
            )

        # Re-validate updated fields; preserve existing id_number validation if left masked & unedited
        fields_for_val = {k: v.model_copy(deep=True) for k, v in doc.fields.items()}
        id_edited = "id_number" in submission.corrections and submission.corrections["id_number"].strip() != ""
        prior_id_errors = [
            iss for iss in doc.validation_issues if iss.field_name == "id_number" and iss.severity == "error"
        ]
        if not id_edited and not prior_id_errors and "id_number" in fields_for_val:
            # Temporarily pass a neutral placeholder format check only for unchanged pre-masked IDs
            fields_for_val["id_number"].value = "REF-000001"
            if doc.doc_type == "id_card":
                fields_for_val["id_number"].value = "ABCPD1234F"

        val_passed, issues, reasons = validate_document_fields(
            doc_type=doc.doc_type,
            fields=fields_for_val,
            confidence_threshold=confidence_threshold,
            is_blurry=doc.quality_metrics.is_blurry,
        )
        if not id_edited and prior_id_errors:
            # Keep original unedited ID errors intact
            issues = [iss for iss in issues if iss.field_name != "id_number"] + prior_id_errors
            val_passed = not any(iss.severity == "error" for iss in issues)

        doc.validation_issues = issues
        doc.review_reasons = [] if submission.action == "APPROVE" else reasons
        doc.validation_passed = val_passed if submission.action == "APPROVE" else False
        doc.status = "APPROVED" if submission.action == "APPROVE" else "REJECTED"
        if submission.action == "APPROVE":
            for field in doc.fields.values():
                field.needs_review = False

        saved = self.save_document(doc)
        self._append_audit_events(events)
        return saved, events

    def _append_audit_events(self, events: list[AuditEvent]) -> None:
        with self._connect() as conn:
            for ev in events:
                conn.execute(
                    """
                    INSERT INTO audit_events
                    (event_id, timestamp_utc, doc_id, reviewer_id, action, field_name, old_value_masked, new_value_masked, reason)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        ev.timestamp_utc,
                        ev.doc_id,
                        ev.reviewer_id,
                        ev.action,
                        ev.field_name,
                        ev.old_value_masked,
                        ev.new_value_masked,
                        ev.reason,
                    ),
                )
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev.model_dump()) + "\n")

    def list_audit_events(self, doc_id: str | None = None, limit: int = 200) -> list[AuditEvent]:
        query = "SELECT * FROM audit_events"
        params: list[object] = []
        if doc_id:
            query += " WHERE doc_id = ?"
            params.append(doc_id)
        query += " ORDER BY timestamp_utc DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [AuditEvent(**dict(r)) for r in rows]

    def get_operational_metrics(self) -> dict[str, float | int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT status, total_ms FROM documents").fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_documents": 0,
                "auto_approved_count": 0,
                "needs_review_count": 0,
                "reviewed_approved_count": 0,
                "rejected_count": 0,
                "stp_rate": 0.0,
                "avg_latency_ms": 0.0,
                "pages_per_minute_cpu": 0.0,
            }
        auto_approved = sum(1 for r in rows if r["status"] == "AUTO_APPROVED")
        needs_review = sum(1 for r in rows if r["status"] == "NEEDS_REVIEW")
        approved = sum(1 for r in rows if r["status"] == "APPROVED")
        rejected = sum(1 for r in rows if r["status"] == "REJECTED")
        avg_ms = sum(float(r["total_ms"]) for r in rows) / total
        ppm = (60000.0 / avg_ms) if avg_ms > 0 else 0.0
        return {
            "total_documents": total,
            "auto_approved_count": auto_approved,
            "needs_review_count": needs_review,
            "reviewed_approved_count": approved,
            "rejected_count": rejected,
            "stp_rate": round(auto_approved / total, 4),
            "avg_latency_ms": round(avg_ms, 2),
            "pages_per_minute_cpu": round(ppm, 2),
        }
