"""FastAPI entrypoint and web UI for PS-03 Intelligent KYC Document Processing."""

from __future__ import annotations

import base64
import json
import secrets
import sys
from functools import lru_cache
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate_path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if candidate_path not in sys.path:
        sys.path.insert(0, candidate_path)

from app.web_ui import render_home_html  # noqa: E402
from kyc_doc.config import get_settings  # noqa: E402
from kyc_doc.ocr import tesseract_telugu_available  # noqa: E402
from kyc_doc.pipeline import KYCPipeline, render_annotated_document  # noqa: E402
from kyc_doc.schemas import AuditEvent, DocumentResult, ReviewSubmission  # noqa: E402

app = FastAPI(
    title="PS-03 Intelligent KYC Document Processing API",
    description="CPU-only KYC document classification, extraction, validation, PII masking, and human review workflow.",
    version="0.1.0",
)

_SAMPLE_SUBDIRS = ("edge_cases", "test")


@lru_cache(maxsize=1)
def get_pipeline() -> KYCPipeline:
    return KYCPipeline(get_settings())


def _sample_root() -> Path:
    return PROJECT_ROOT / "data" / "synthetic"


def _list_bundled_samples() -> list[str]:
    root = _sample_root()
    if not root.exists():
        return []
    samples: list[str] = []
    for subdir in _SAMPLE_SUBDIRS:
        folder = root / subdir
        if folder.is_dir():
            for png in sorted(folder.glob("*.png")):
                samples.append(f"{subdir}/{png.name}")
    return samples


def _resolve_sample_path(sample_name: str) -> Path:
    root = _sample_root().resolve()
    candidate = (root / sample_name).resolve()
    if not candidate.is_relative_to(root) or candidate.suffix.lower() != ".png" or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Sample document not found.")
    return candidate


def _process_bytes(raw_bytes: bytes, filename: str) -> DocumentResult:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        pipeline = get_pipeline()
        return pipeline.process_document(raw_bytes, filename=filename, persist=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _process_with_preview(raw_bytes: bytes, filename: str) -> dict[str, object]:
    doc = _process_bytes(raw_bytes, filename=filename)

    annotated_data_url: str | None = None
    if doc.annotated_image_path and Path(doc.annotated_image_path).is_file():
        encoded = base64.b64encode(Path(doc.annotated_image_path).read_bytes()).decode("ascii")
        annotated_data_url = f"data:image/png;base64,{encoded}"

    return {
        "document": doc.model_dump(),
        "annotated_image_data_url": annotated_data_url,
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    nonce = secrets.token_urlsafe(16)
    html_body = render_home_html(nonce=nonce, sample_names=_list_bundled_samples())
    csp = "; ".join(
        [
            "default-src 'self'",
            f"script-src 'nonce-{nonce}'",
            f"style-src 'nonce-{nonce}'",
            "img-src 'self' data:",
            "object-src 'none'",
            "base-uri 'none'",
            "frame-ancestors 'none'",
        ]
    )
    return HTMLResponse(
        content=html_body,
        headers={
            "Content-Security-Policy": csp,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "strict-origin-when-cross-origin",
            "X-Frame-Options": "DENY",
        },
    )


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
    return _process_bytes(raw_bytes, filename=file.filename or "upload.png")


@app.post("/api/v1/web-process")
async def process_kyc_web(file: UploadFile = File(...)) -> dict[str, object]:
    raw_bytes = await file.read()
    return _process_with_preview(raw_bytes, filename=file.filename or "upload.png")


@app.post("/api/v1/web-process-sample")
def process_kyc_sample(sample_name: str = Query(...)) -> dict[str, object]:
    sample_path = _resolve_sample_path(sample_name)
    return _process_with_preview(sample_path.read_bytes(), filename=sample_path.name)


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
