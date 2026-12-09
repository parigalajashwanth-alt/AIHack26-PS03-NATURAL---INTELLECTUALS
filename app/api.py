"""FastAPI backend service for PS-03 Intelligent KYC Document Processing."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kyc_doc.config import get_settings  # noqa: E402
from kyc_doc.ocr import tesseract_telugu_available  # noqa: E402
from kyc_doc.pipeline import KYCPipeline, render_annotated_document  # noqa: E402
from kyc_doc.schemas import AuditEvent, DocumentResult, ReviewSubmission  # noqa: E402

app = FastAPI(
    title="PS-03 Intelligent KYC Document Processing API",
    description="CPU-only KYC document classification, extraction, validation, PII masking, and human review workflow.",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_pipeline() -> KYCPipeline:
    return KYCPipeline(get_settings())


@app.get("/health")
def health() -> dict[str, object]:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "cpu_only": True,
        "doc_classifier_trained": pipeline.classifier.is_trained_model_loaded,
        "field_ranker_trained": pipeline.extractor.is_trained_model_loaded,
        "telugu_tesseract_available": tesseract_telugu_available(),
    }


@app.post("/api/v1/process", response_model=DocumentResult)
async def process_kyc_document(file: UploadFile = File(...)) -> DocumentResult:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        pipeline = get_pipeline()
        return pipeline.process_document(raw_bytes, filename=file.filename or "upload.png", persist=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/queue", response_model=list[DocumentResult])
def list_review_queue(
    status: str | None = Query(default="NEEDS_REVIEW"),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[DocumentResult]:
    pipeline = get_pipeline()
    filter_status = None if status == "ALL" else status
    return pipeline.audit_store.list_documents(status=filter_status, limit=limit)


@app.get("/api/v1/documents/{doc_id}", response_model=DocumentResult)
def get_document(doc_id: str) -> DocumentResult:
    pipeline = get_pipeline()
    doc = pipeline.audit_store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@app.get("/api/v1/documents/{doc_id}/image")
def get_document_image(
    doc_id: str,
    kind: str = Query(default="annotated", pattern="^(annotated|clean)$"),
    highlight: str | None = Query(default=None),
) -> Response:
    pipeline = get_pipeline()
    doc = pipeline.audit_store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    target_path = doc.annotated_image_path if (kind == "annotated" and not highlight) else doc.image_path
    if not target_path or not Path(target_path).exists():
        raise HTTPException(status_code=404, detail="Document image artifact not found.")

    if kind == "annotated" and highlight:
        clean_bgr = cv2.imread(str(doc.image_path), cv2.IMREAD_COLOR)
        if clean_bgr is None:
            raise HTTPException(status_code=404, detail="Clean image unreadable.")
        rendered = render_annotated_document(clean_bgr, doc.fields, doc.telugu_fields, highlight_field=highlight)
        ok, buf = cv2.imencode(".png", rendered)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode PNG.")
        return Response(content=buf.tobytes(), media_type="image/png")

    return Response(content=Path(target_path).read_bytes(), media_type="image/png")


@app.post("/api/v1/review/{doc_id}")
def submit_document_review(doc_id: str, submission: ReviewSubmission) -> dict[str, object]:
    pipeline = get_pipeline()
    try:
        updated, events = pipeline.audit_store.submit_review(
            doc_id=doc_id,
            submission=submission,
            confidence_threshold=pipeline.settings.confidence_threshold,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "document": updated.model_dump(),
        "audit_events": [ev.model_dump() for ev in events],
    }


@app.get("/api/v1/audit", response_model=list[AuditEvent])
def list_audit_trail(
    doc_id: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> list[AuditEvent]:
    pipeline = get_pipeline()
    return pipeline.audit_store.list_audit_events(doc_id=doc_id, limit=limit)


@app.get("/api/v1/metrics")
def get_metrics() -> dict[str, object]:
    pipeline = get_pipeline()
    ops = pipeline.audit_store.get_operational_metrics()
    bench_path = PROJECT_ROOT / "docs" / "metrics.json"
    benchmark = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
    return {"operational": ops, "benchmark": benchmark}
