"""Unit and integration tests for PS-03 Intelligent KYC Document Processing."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kyc_doc.audit import AuditStore  # noqa: E402
from kyc_doc.pii_masking import PIIMaskingLogFilter, mask_sensitive_number, mask_text_pii  # noqa: E402
from kyc_doc.preprocess import estimate_skew_angle, preprocess_document, rotate_image_bound  # noqa: E402
from kyc_doc.schemas import ExtractedField, ReviewSubmission  # noqa: E402
from kyc_doc.validator import (  # noqa: E402
    classify_id_format,
    compute_verhoeff_check_digit,
    validate_document_fields,
    verify_verhoeff_checksum,
)


def test_pii_masking_id_and_logs() -> None:
    assert mask_sensitive_number("ABCDE1234F") == "XXXXXX234F"
    assert mask_sensitive_number("2345 6789 0123") == "XXXX XXXX 0123"
    scrubbed = mask_text_pii("PAN ABCDE1234F Aadhaar 2345 6789 0123 Phone 9876543210")
    assert "ABCDE1234F" not in scrubbed
    assert "2345 6789 0123" not in scrubbed
    assert "9876543210" not in scrubbed

    log_filter = PIIMaskingLogFilter()
    rec = logging.LogRecord("test", logging.INFO, "", 0, "User PAN %s", ("ABCDE1234F",), None)
    assert log_filter.filter(rec)
    assert "ABCDE1234F" not in str(rec.args)


def test_verhoeff_and_id_validation() -> None:
    prefix = "45678912345"
    valid_aadhaar = prefix + compute_verhoeff_check_digit(prefix)
    assert verify_verhoeff_checksum(valid_aadhaar)
    kind, ok, _ = classify_id_format(valid_aadhaar)
    assert kind == "AADHAAR" and ok

    # Flip last digit -> checksum must fail
    bad_last = str((int(valid_aadhaar[-1]) + 1) % 10)
    bad_aadhaar = prefix + bad_last
    kind_bad, ok_bad, _ = classify_id_format(bad_aadhaar)
    assert kind_bad == "AADHAAR" and not ok_bad

    assert classify_id_format("ABCPD1234F")[1] is True
    assert classify_id_format("ABCDD1234F")[1] is False


def test_cross_field_and_date_validation() -> None:
    fields = {
        "name": ExtractedField(field_name="name", value="ABCPD1234F", masked_value="XXXXXX234F", confidence=0.95),
        "date": ExtractedField(field_name="date", value="31/02/2025", masked_value="31/02/2025", confidence=0.95),
        "id_number": ExtractedField(field_name="id_number", value="ABCPD1234F", masked_value="XXXXXX234F", confidence=0.95),
        "address": ExtractedField(field_name="address", value="42 MG Road, Hyderabad 500034", masked_value="42 MG Road, Hyderabad 500034", confidence=0.95),
    }
    passed, issues, _ = validate_document_fields("id_card", fields, confidence_threshold=0.80)
    assert not passed
    rule_ids = {i.rule_id for i in issues}
    assert "VAL_DATE_FORMAT" in rule_ids
    assert "VAL_CROSS_NAME_EQ_ID" in rule_ids


def test_deskew_recovers_tilted_text_image() -> None:
    canvas = np.full((600, 900, 3), 255, dtype=np.uint8)
    for y in (120, 200, 280, 360, 440):
        cv2.putText(canvas, "APPLICANT NAME: AARAV SHARMA KYC", (80, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    tilted = rotate_image_bound(canvas, -10.0)
    gray_tilted = cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY)
    est = estimate_skew_angle(gray_tilted)
    assert abs(abs(est) - 10.0) < 3.5

    deskewed_img, metrics = preprocess_document(tilted)
    assert metrics.deskewed is True
    residual_angle = estimate_skew_angle(cv2.cvtColor(deskewed_img, cv2.COLOR_BGR2GRAY))
    assert abs(residual_angle) < 2.5


def test_audit_trail_records_masked_corrections(tmp_path: Path) -> None:
    from kyc_doc.schemas import DocumentResult, QualityMetrics, TimingsMs

    store = AuditStore(tmp_path / "audit.db", tmp_path / "audit.jsonl")
    doc = DocumentResult(
        doc_id="KYC-TEST001",
        filename="sample.png",
        created_at_utc="2026-12-08T05:00:00+00:00",
        doc_type="id_card",
        doc_type_confidence=0.94,
        status="NEEDS_REVIEW",
        fields={
            "name": ExtractedField(field_name="name", value="Aarav Shrma", masked_value="Aarav Shrma", confidence=0.68, needs_review=True),
            "date": ExtractedField(field_name="date", value="12/05/1995", masked_value="12/05/1995", confidence=0.95),
            "id_number": ExtractedField(field_name="id_number", value="ABCPX1234F", masked_value="XXXXXX234F", confidence=0.94),
            "address": ExtractedField(field_name="address", value="42 MG Road, Hyderabad 500034", masked_value="42 MG Road, Hyderabad 500034", confidence=0.92),
        },
        validation_passed=True,
        quality_metrics=QualityMetrics(image_width=900, image_height=600),
        timings_ms=TimingsMs(total_ms=850.0),
    )
    saved = store.save_document(doc)
    assert saved.fields["id_number"].value == "XXXXXX234F"

    updated, events = store.submit_review(
        "KYC-TEST001",
        ReviewSubmission(
            reviewer_id="REV-99",
            action="APPROVE",
            corrections={"name": "Aarav Sharma", "id_number": "ABCPE1234F"},
            reason="Fixed spelling and PAN",
        ),
    )
    assert updated.status == "APPROVED"
    assert updated.fields["id_number"].masked_value == "XXXXXX234F"
    assert len(events) == 2
    jsonl_text = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "ABCPE1234F" not in jsonl_text
    assert "XXXXXX234F" in jsonl_text


def test_fastapi_endpoints_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("APP_LOG_PATH", str(tmp_path / "app.log"))

    from kyc_doc.config import get_settings

    get_settings.cache_clear()
    sys.path.insert(0, str(PROJECT_ROOT))
    from app.api import app as api_app, get_pipeline
    from app.main import app

    assert api_app is app
    get_pipeline.cache_clear()
    client = TestClient(app)

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "text/html" in home_resp.headers["content-type"]
    assert home_resp.headers["x-frame-options"] == "DENY"
    assert home_resp.headers["x-content-type-options"] == "nosniff"
    assert "script-src 'nonce-" in home_resp.headers["content-security-policy"]
    assert "Intelligent KYC Document Processing" in home_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["cpu_only"] is True

    # Create a quick synthetic image in memory and upload to /api/v1/process and /api/v1/web-process
    canvas = np.full((500, 900, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "CUSTOMER KYC APPLICATION FORM", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(canvas, "Applicant Name: Priya Sharma", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    cv2.putText(canvas, "Date of Birth: 14/08/1996", (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    cv2.putText(canvas, "ID Number: ABCPD1234F", (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    cv2.putText(canvas, "Address: 42 MG Road, Hyderabad - 500034", (40, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    ok, png_buf = cv2.imencode(".png", canvas)
    assert ok

    proc_resp = client.post("/api/v1/process", files={"file": ("smoke_form.png", png_buf.tobytes(), "image/png")})
    assert proc_resp.status_code == 200
    payload = proc_resp.json()
    assert payload["timings_ms"]["total_ms"] < 3000.0
    assert payload["fields"]["id_number"]["value"] in {None, "XXXXXX234F"}

    web_resp = client.post("/api/v1/web-process", files={"file": ("smoke_form.png", png_buf.tobytes(), "image/png")})
    assert web_resp.status_code == 200
    web_payload = web_resp.json()
    assert web_payload["document"]["fields"]["id_number"]["value"] in {None, "XXXXXX234F"}
    assert web_payload["annotated_image_data_url"].startswith("data:image/png;base64,")

    assert client.post("/api/v1/web-process-sample", params={"sample_name": "../.env"}).status_code == 404
    sample_file = PROJECT_ROOT / "data" / "synthetic" / "test" / "test_form_00_clean.png"
    if sample_file.is_file():
        sample_resp = client.post(
            "/api/v1/web-process-sample",
            params={"sample_name": "test/test_form_00_clean.png"},
        )
        assert sample_resp.status_code == 200
        assert sample_resp.json()["annotated_image_data_url"].startswith("data:image/png;base64,")

    assert client.get("/api/v1/metrics").status_code == 200
    get_pipeline.cache_clear()
    get_settings.cache_clear()


def test_vercel_config_defaults_to_temp_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    import tempfile

    for env_key in ("DATA_DIR", "AUDIT_DB_PATH", "AUDIT_LOG_PATH", "APP_LOG_PATH", "MODEL_DIR"):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("VERCEL", "1")

    from kyc_doc.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()
    temp_root = Path(tempfile.gettempdir()) / "kyc_doc"
    assert settings.data_dir == temp_root / "data"
    assert settings.audit_db_path == temp_root / "data" / "audit" / "kyc_audit.db"
    assert settings.model_dir == PROJECT_ROOT / "models"
    get_settings.cache_clear()
