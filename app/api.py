"""Backward-compatible FastAPI module alias re-exporting app.main."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import (  # noqa: E402, F401
    app,
    get_document,
    get_document_image,
    get_metrics,
    get_pipeline,
    health,
    home,
    list_audit_trail,
    list_review_queue,
    process_kyc_document,
    process_kyc_sample,
    process_kyc_web,
    submit_document_review,
)
