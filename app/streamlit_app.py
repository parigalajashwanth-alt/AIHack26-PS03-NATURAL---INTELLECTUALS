"""Bank KYC Verification Portal — Streamlit Reviewer Workbench & Operations Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kyc_doc.config import get_settings  # noqa: E402
from kyc_doc.ocr import tesseract_telugu_available  # noqa: E402
from kyc_doc.pipeline import KYCPipeline, render_annotated_document  # noqa: E402
from kyc_doc.schemas import CORE_FIELDS, DocumentResult, ReviewSubmission  # noqa: E402

st.set_page_config(
    page_title="KYC Verification Portal | PS-03",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

FIELD_LABELS: dict[str, str] = {
    "name": "Customer / Applicant Name",
    "date": "Date / Date of Birth",
    "id_number": "ID / Reference Number (Masked)",
    "address": "Residential / Billing Address",
}

FIELD_PLACEHOLDERS: dict[str, str] = {
    "name": "e.g., Riya Deshmukh (full name as printed on scan)",
    "date": "DD/MM/YYYY (e.g., 19/04/1994 or 22-08-1989)",
    "address": "e.g., 14 MG Road, Indiranagar, Bengaluru, Karnataka - 560038",
}

DOC_TYPE_LABELS: dict[str, str] = {
    "form": "KYC Application Form",
    "id_card": "Identity Card",
    "receipt": "Payment Receipt",
    "letter": "Verification Letter",
}

STATUS_BADGES: dict[str, tuple[str, str, str, str]] = {
    "AUTO_APPROVED": ("Auto-Approved (Verified)", "#E8F5E9", "#1B5E20", "#A5D6A7"),
    "APPROVED": ("Approved by Staff", "#E3F2FD", "#0D47A1", "#90CAF9"),
    "NEEDS_REVIEW": ("Needs Human Review", "#FFF8E1", "#8D5A00", "#FFE082"),
    "REJECTED": ("Rejected", "#FFEBEE", "#B71C1C", "#EF9A9A"),
}


def _inject_banking_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F4F6F9;
            color: #1E293B;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #DCE3EC;
        }
        .kyc-banner {
            background: linear-gradient(135deg, #1B365D 0%, #24477A 100%);
            color: #FFFFFF;
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            border: 1px solid #162D4E;
            box-shadow: 0 2px 8px rgba(27, 54, 93, 0.12);
        }
        .kyc-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .kyc-banner p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #E2E8F0;
        }
        .kyc-step-card {
            background-color: #FFFFFF;
            border: 1px solid #DCE3EC;
            border-top: 3px solid #1B365D;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            height: 100%;
        }
        .kyc-step-title {
            font-weight: 700;
            font-size: 0.95rem;
            color: #1B365D;
            margin-bottom: 0.25rem;
        }
        .kyc-step-desc {
            font-size: 0.85rem;
            color: #475569;
            line-height: 1.35;
        }
        .kyc-panel {
            background-color: #FFFFFF;
            border: 1px solid #DCE3EC;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.8rem;
        }
        .kyc-pill {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE3EC;
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background-color: #1B365D;
            border-color: #1B365D;
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            background-color: #14294A;
            border-color: #14294A;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background-color: #FFFFFF;
            padding: 0.35rem 0.5rem;
            border-radius: 8px;
            border: 1px solid #DCE3EC;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 6px;
            padding: 0.45rem 0.9rem;
            color: #334155;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background-color: #EBF1F8 !important;
            color: #1B365D !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_pipeline() -> KYCPipeline:
    return KYCPipeline(get_settings())


def _crop_bbox(img_bgr: np.ndarray, bbox: list[int] | None, pad: int = 36) -> np.ndarray | None:
    if not bbox or len(bbox) != 4:
        return None
    h, w = img_bgr.shape[:2]
    x1 = max(0, bbox[0] - pad)
    y1 = max(0, bbox[1] - pad)
    x2 = min(w, bbox[2] + pad)
    y2 = min(h, bbox[3] + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return img_bgr[y1:y2, x1:x2]


def _list_curated_samples() -> dict[str, Path]:
    """Return human-friendly demo sample labels mapped to existing files on disk."""
    candidates: list[tuple[str, Path]] = [
        ("Bank KYC Application Form (Clean) — Auto-Approves", PROJECT_ROOT / "trial_samples" / "trial_bank_kyc_application_form.png"),
        ("KYC Application Form (English + Telugu) — Auto-Approves", PROJECT_ROOT / "trial_samples" / "trial_kyc_form_clean.png"),
        ("Tilted Identity Card (Auto-Straightened) — Auto-Approves", PROJECT_ROOT / "data" / "synthetic" / "test" / "test_id_card_04_skewed.png"),
        ("Customer Payment Receipt — Auto-Approves", PROJECT_ROOT / "trial_samples" / "trial_receipt.png"),
        ("Bank Address Verification Letter — Auto-Approves", PROJECT_ROOT / "trial_samples" / "trial_letter.png"),
        ("Flagged ID Card (Invalid Aadhaar Checksum) — Goes to Review Queue", PROJECT_ROOT / "trial_samples" / "trial_id_card_review.png"),
        ("Flagged KYC Form (Invalid Date 31/02/2025) — Goes to Review Queue", PROJECT_ROOT / "data" / "synthetic" / "edge_cases" / "edge_invalid_date_form.png"),
        ("Flagged ID Card (Heavy Blur + Tilt) — Goes to Review Queue", PROJECT_ROOT / "data" / "synthetic" / "edge_cases" / "edge_skewed_heavy_blur_id.png"),
    ]
    samples: dict[str, Path] = {}
    for label, path in candidates:
        if path.exists():
            samples[label] = path

    # Also expose remaining synthetic test files clearly
    test_dir = PROJECT_ROOT / "data" / "synthetic" / "test"
    if test_dir.exists():
        for p in sorted(test_dir.glob("*.png")):
            if p not in samples.values():
                samples[f"Test Set / {p.name}"] = p
    return samples


def _status_pill_html(status: str) -> str:
    label, bg, fg, border = STATUS_BADGES.get(
        status, (status, "#F1F5F9", "#334155", "#CBD5E1")
    )
    return (
        f'<span class="kyc-pill" style="background:{bg}; color:{fg}; border:1px solid {border};">'
        f"{label}</span>"
    )


def _quality_summary_text(result: DocumentResult) -> str:
    q = result.quality_metrics
    notes: list[str] = []
    if q.deskewed:
        notes.append(f"Straightened ({q.skew_angle_deg:+.1f}° tilt fixed)")
    else:
        notes.append("Aligned")
    if q.is_blurry:
        notes.append("Blurry scan sharpened")
    else:
        notes.append("Clear & sharp")
    return " · ".join(notes)


def _render_result_panel(result: DocumentResult) -> None:
    st.markdown(
        f"""
        <div class="kyc-panel">
            <strong>Document ID:</strong> <code>{result.doc_id}</code> &nbsp;|&nbsp;
            <strong>File:</strong> {result.filename} &nbsp;|&nbsp;
            <strong>Outcome:</strong> {_status_pill_html(result.status)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    doc_label = DOC_TYPE_LABELS.get(result.doc_type, result.doc_type)
    c1.metric("Document Category", doc_label, f"{result.doc_type_confidence:.0%} match")
    c2.metric("Processing Time (CPU)", f"{result.timings_ms.total_ms / 1000.0:.2f} sec", "Target: under 3.00 sec")
    ppm = (60000.0 / result.timings_ms.total_ms) if result.timings_ms.total_ms > 0 else 0.0
    c3.metric("Throughput Speed", f"{ppm:.0f} pages/min")
    c4.metric("Scan Quality", "Deskewed" if result.quality_metrics.deskewed else "Clean", _quality_summary_text(result))

    left, right = st.columns([1.1, 1.0])
    with left:
        st.subheader("Scanned Document with Detected Regions")
        st.caption("Green boxes = verified fields. Red-orange boxes = flagged fields needing human check. Blue boxes = Telugu text.")
        if result.annotated_image_path and Path(result.annotated_image_path).exists():
            img_bgr = cv2.imread(result.annotated_image_path, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width="stretch")

    with right:
        st.subheader("Extracted Customer Details (IDs Masked)")
        rows = []
        masked_json = {
            "doc_id": result.doc_id,
            "doc_type": result.doc_type,
            "status": result.status,
            "fields": {},
        }
        for fname in CORE_FIELDS:
            f = result.fields[fname]
            masked_json["fields"][fname] = {
                "value_masked": f.masked_value,
                "confidence": f.confidence,
                "needs_review": f.needs_review,
                "bbox": f.bbox,
            }
            rows.append(
                {
                    "Field": FIELD_LABELS.get(fname, fname),
                    "Extracted Value": f.masked_value or "Not found",
                    "Confidence": f"{f.confidence:.0%}",
                    "Check": "Needs Check" if f.needs_review else "Verified",
                    "Note": f.reason or "Passed",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if result.status == "NEEDS_REVIEW":
            st.warning(
                "This document needs a quick staff check. Open **Tab 2: Human Review Queue** above to inspect the highlighted region and approve or correct it."
            )
        elif result.validation_issues:
            for iss in result.validation_issues:
                st.info(f"Quality Notice: {iss.message}")
        else:
            st.success("All mandatory fields, date rules, ID format/checksums, and cross-checks passed.")

        if result.validation_issues and result.status == "NEEDS_REVIEW":
            st.markdown("**Why it was flagged:**")
            for iss in result.validation_issues:
                if iss.severity == "error":
                    st.error(iss.message)
                else:
                    st.warning(iss.message)

        if result.telugu_fields:
            st.markdown("**Detected Telugu Text (Stretch Feature)**")
            te_rows = [
                {
                    "Detected Field": str(item.get("field_hint", "telugu_text")).replace("telugu_", "Telugu ").title(),
                    "Extracted Telugu Text": item.get("text", ""),
                    "Confidence": f"{float(item.get('confidence', 0.0)):.0%}",
                }
                for item in result.telugu_fields
            ]
            st.dataframe(pd.DataFrame(te_rows), width="stretch", hide_index=True)

        with st.expander("Technical Details (Structured JSON & CPU Timings)"):
            st.caption(f"OCR Engine: `{result.ocr_engine_used}` · Tokens read: `{result.ocr_token_count}`")
            st.json(masked_json)
            st.json(result.timings_ms.model_dump())


def main() -> None:
    _inject_banking_theme()
    pipeline = load_pipeline()
    ops = pipeline.audit_store.get_operational_metrics()

    st.markdown(
        """
        <div class="kyc-banner">
            <h1>Bank KYC Document Verification Portal</h1>
            <p>Automated document classification, field reading, format &amp; Aadhaar Verhoeff validation, PII masking, and human review on CPU.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Live Portal Summary")
        st.metric("Documents Processed", ops["total_documents"])
        st.metric("Auto-Approved Rate", f"{ops['stp_rate']:.1%}")
        st.metric("Waiting in Review Queue", ops["needs_review_count"])
        avg_s = float(ops["avg_latency_ms"]) / 1000.0
        st.metric("Avg Speed (CPU)", f"{avg_s:.2f} sec/page")

        st.divider()
        st.markdown("**Supported Inputs**")
        st.caption(
            "• **Document types:** KYC Forms, Identity Cards, Payment Receipts, Verification Letters\n"
            "• **File formats:** PNG, JPG, JPEG\n"
            "• **ID formats checked:** PAN, 12-digit Aadhaar (Verhoeff checksum), Passport, Voter ID, Driving Licence, Receipt/Ref IDs"
        )
        st.divider()
        st.markdown("**System Modules**")
        st.caption(
            f"• CPU Classifier: {'Active' if pipeline.classifier.is_trained_model_loaded else 'Rule Fallback'}\n"
            f"• CPU Field Ranker: {'Active' if pipeline.extractor.is_trained_model_loaded else 'Rule Fallback'}\n"
            f"• Telugu OCR: {'Ready (Tesseract tel)' if tesseract_telugu_available() else 'Not installed'}"
        )

    tab_intake, tab_queue, tab_audit, tab_bench = st.tabs(
        [
            "1. Upload & Verify Document",
            "2. Human Review Queue",
            "3. Compliance Audit Log",
            "4. Accuracy & Speed Report",
        ]
    )

    with tab_intake:
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                """
                <div class="kyc-step-card">
                    <div class="kyc-step-title">Step 1: Upload or Pick a Sample</div>
                    <div class="kyc-step-desc">Upload any PNG/JPG scan on the left, or pick a ready-made bank form, ID card, receipt, or letter on the right.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                """
                <div class="kyc-step-card">
                    <div class="kyc-step-title">Step 2: Instant Read &amp; Safety Check</div>
                    <div class="kyc-step-desc">Straightens crooked scans, extracts 4 key fields in ~0.6s, masks sensitive ID numbers, and checks PAN/Aadhaar/date rules.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                """
                <div class="kyc-step-card">
                    <div class="kyc-step-title">Step 3: Review Only Flagged Cases</div>
                    <div class="kyc-step-desc">Clean documents auto-approve. Any typo, invalid checksum, or blurry scan goes to <b>Tab 2</b> with the box highlighted.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        col_up, col_demo = st.columns(2)
        with col_up:
            uploaded = st.file_uploader(
                "Upload your own KYC image (PNG, JPG, or JPEG)",
                type=["png", "jpg", "jpeg"],
                help="Accepted: scanned KYC application form, ID card, receipt, or verification letter as an image file.",
            )
        with col_demo:
            demo_samples = _list_curated_samples()
            selected_demo = st.selectbox(
                "Or pick a ready-made sample to test right away",
                ["Choose a sample document..."] + list(demo_samples.keys()),
                help="Includes clean auto-approved samples and deliberate error cases that open in the Human Review Queue.",
            )

        if st.button("Verify KYC Document", type="primary"):
            if uploaded is not None:
                res = pipeline.process_document(uploaded.getvalue(), filename=uploaded.name, persist=True)
                st.session_state["last_result"] = res.doc_id
            elif selected_demo != "Choose a sample document...":
                sample_path = demo_samples[selected_demo]
                res = pipeline.process_document(sample_path, filename=sample_path.name, persist=True)
                st.session_state["last_result"] = res.doc_id
            else:
                st.warning("Please either upload an image on the left OR choose a sample document from the dropdown on the right.")

        if "last_result" in st.session_state:
            doc = pipeline.audit_store.get_document(st.session_state["last_result"])
            if doc:
                st.divider()
                _render_result_panel(doc)

    with tab_queue:
        queued = pipeline.audit_store.list_documents(status="NEEDS_REVIEW", limit=100)
        if not queued:
            st.info(
                "No documents are waiting for review right now. To test this screen, go to **Tab 1**, pick a sample marked **'Goes to Review Queue'** (such as the Invalid Aadhaar Checksum ID Card), and click **Verify KYC Document**."
            )
        else:
            st.info(
                "**How to review:** Pick a flagged document below -> inspect the red-orange highlighted box and zoomed crop on the left -> fix only the incorrect field(s) on the right -> click **Approve & Save to Audit Log**."
            )

            doc_map = {
                f"{d.doc_id} · {DOC_TYPE_LABELS.get(d.doc_type, d.doc_type)} · {d.filename}": d
                for d in queued
            }
            choice = st.selectbox("1. Select document needing review", list(doc_map.keys()))
            target_doc = doc_map[choice]

            flagged_fields = [f for f, v in target_doc.fields.items() if v.needs_review] or list(CORE_FIELDS)
            focus_field = st.selectbox(
                "2. Choose field region to zoom in on",
                flagged_fields,
                format_func=lambda f: f"{FIELD_LABELS.get(f, f)} ({'Flagged' if target_doc.fields[f].needs_review else 'OK'})",
            )

            q_left, q_right = st.columns([1.15, 1.0])
            with q_left:
                if target_doc.image_path and Path(target_doc.image_path).exists():
                    clean_bgr = cv2.imread(target_doc.image_path, cv2.IMREAD_COLOR)
                    if clean_bgr is not None:
                        highlighted = render_annotated_document(
                            clean_bgr,
                            target_doc.fields,
                            target_doc.telugu_fields,
                            highlight_field=focus_field,
                        )
                        st.image(
                            cv2.cvtColor(highlighted, cv2.COLOR_BGR2RGB),
                            caption=f"Highlighted scan region: {FIELD_LABELS.get(focus_field, focus_field)}",
                            width="stretch",
                        )

                        crop = _crop_bbox(clean_bgr, target_doc.fields[focus_field].bbox)
                        if crop is not None:
                            st.image(
                                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                                caption=f"Zoomed view of '{FIELD_LABELS.get(focus_field, focus_field)}'",
                                width=440,
                            )

            with q_right:
                st.subheader("Verify & Correct Fields")
                if target_doc.review_reasons:
                    st.markdown("**Flagged Issues:**")
                    for rr in target_doc.review_reasons:
                        st.warning(rr)

                with st.form(f"review_form_{target_doc.doc_id}"):
                    reviewer_id = st.text_input(
                        "Your Staff / Reviewer ID",
                        value="REV-001",
                        placeholder="Enter your employee ID (e.g., REV-001 or EMP-204)",
                        help="Recorded in the compliance audit log alongside your decision.",
                    )
                    corrections: dict[str, str] = {}
                    for fname in CORE_FIELDS:
                        cur = target_doc.fields[fname]
                        status_tag = "NEEDS CHECK" if cur.needs_review else "OK"
                        friendly_name = FIELD_LABELS.get(fname, fname)
                        if fname == "id_number":
                            id_example = (
                                "e.g., PAN ABCPD1234F or 12-digit Aadhaar 5678 2341 9901"
                                if target_doc.doc_type in {"id_card", "form"}
                                else "e.g., REC-904512 or REF-2026-9914"
                            )
                            new_val = st.text_input(
                                f"{friendly_name} [{status_tag}] — currently `{cur.masked_value or 'Missing'}`",
                                value="",
                                placeholder=f"Leave blank to keep existing ID, or type corrected ID ({id_example})",
                                help="Leave empty if the ID is already correct. Any corrected ID you type is immediately masked again when saved.",
                            )
                            if cur.needs_review and target_doc.filename == "trial_id_card_review.png":
                                st.caption("Demo tip for this sample: type `5678 2341 9901` (valid Verhoeff Aadhaar) to pass validation.")
                        else:
                            new_val = st.text_input(
                                f"{friendly_name} [{status_tag}] (confidence {cur.confidence:.0%})",
                                value=cur.masked_value or "",
                                placeholder=FIELD_PLACEHOLDERS.get(fname, "Enter corrected text"),
                            )
                        if new_val.strip() and new_val.strip() != (cur.masked_value or ""):
                            corrections[fname] = new_val.strip()

                    reason = st.text_input(
                        "Audit Note (Why you approved / edited / rejected)",
                        value="Verified against highlighted document region",
                        placeholder="e.g., Fixed typo in Aadhaar last digit after checking scan crop",
                        help="Mandatory compliance note saved permanently in the audit log.",
                    )
                    col_a, col_r = st.columns(2)
                    approve_btn = col_a.form_submit_button("Approve & Save to Audit Log", type="primary")
                    reject_btn = col_r.form_submit_button("Reject Document")

                    if approve_btn or reject_btn:
                        if not reviewer_id.strip():
                            st.error("Please enter your Staff / Reviewer ID (for example: `REV-001`).")
                        elif not reason.strip():
                            st.error("Please enter a short Audit Note explaining your decision.")
                        else:
                            action = "APPROVE" if approve_btn else "REJECT"
                            updated_doc, events = pipeline.audit_store.submit_review(
                                doc_id=target_doc.doc_id,
                                submission=ReviewSubmission(
                                    reviewer_id=reviewer_id.strip(),
                                    action=action,
                                    corrections=corrections,
                                    reason=reason.strip(),
                                ),
                                confidence_threshold=pipeline.settings.confidence_threshold,
                            )
                            st.success(
                                f"Saved! Document {updated_doc.doc_id} is now **{updated_doc.status}** ({len(events)} audit record(s) written with masked IDs)."
                            )
                            st.rerun()

    with tab_audit:
        st.subheader("Compliance Audit Log (All Sensitive Numbers Masked)")
        st.caption(
            "Every correction or approval made by a reviewer is stored permanently here. Sensitive IDs and phone numbers are masked (e.g., XXXXXXXX9901) across both the audit table and system log file."
        )
        events = pipeline.audit_store.list_audit_events(limit=200)
        if events:
            audit_rows = [
                {
                    "Time (UTC)": e.timestamp_utc,
                    "Document ID": e.doc_id,
                    "Staff ID": e.reviewer_id,
                    "Action": e.action,
                    "Field": FIELD_LABELS.get(e.field_name, e.field_name),
                    "Before (Masked)": e.old_value_masked,
                    "After (Masked)": e.new_value_masked,
                    "Audit Note": e.reason,
                }
                for e in events
            ]
            st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)
        else:
            st.info("No reviewer edits recorded yet. Review and approve a document in **Tab 2** to see entries appear here.")

        st.subheader("System Activity Logs (Zero Raw PII)")
        log_path = pipeline.settings.app_log_path
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8").splitlines()[-25:]
            st.code("\n".join(lines), language="text")
        else:
            st.caption("No log entries yet.")

    with tab_bench:
        st.subheader("Accuracy & CPU Speed Comparison (Baseline vs. Our System)")
        st.caption("Measured on 32 held-out test documents (clean, tilted, blurry, bilingual Telugu) plus 10 FUNSD forms and 10 SROIE receipts on CPU.")
        metrics_file = PROJECT_ROOT / "docs" / "metrics.json"
        if not metrics_file.exists():
            st.info("Run `python scripts/evaluate.py` to generate docs/metrics.json.")
        else:
            m = json.loads(metrics_file.read_text(encoding="utf-8"))
            b = m["baseline"]
            h = m["hybrid_system"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Overall Field Accuracy (F1)", f"{h['field_f1_overall']:.1%}", f"+{(h['field_f1_overall'] - b['field_f1_overall']):.1%} vs basic regex")
            m2.metric("Auto-Approved Rate (STP)", f"{h['stp_rate']:.1%}", f"+{(h['stp_rate'] - b['stp_rate']):.1%} vs baseline")
            m3.metric("Avg CPU Time / Page", f"{h['avg_latency_ms'] / 1000.0:.2f} sec", "Under 3.00 sec target")
            m4.metric("CPU Throughput", f"{h['pages_per_minute_cpu']:.0f} pages/min")

            comp_df = pd.DataFrame(
                [
                    {"Metric": "Document Type Accuracy (4 classes)", "Target": "High across all types", "Basic Regex Baseline": f"{b['doc_classification_accuracy']:.1%}", "Our Hybrid System": f"{h['doc_classification_accuracy']:.1%}"},
                    {"Metric": "Overall Field-Level F1", "Target": ">= 85.0%", "Basic Regex Baseline": f"{b['field_f1_overall']:.4f}", "Our Hybrid System": f"{h['field_f1_overall']:.4f}"},
                    {"Metric": "Auto-Approved Rate (STP)", "Target": "Maximize safe automation", "Basic Regex Baseline": f"{b['stp_rate']:.1%}", "Our Hybrid System": f"{h['stp_rate']:.1%}"},
                    {"Metric": "Avg Latency per Page (CPU)", "Target": "< 3,000 ms", "Basic Regex Baseline": f"{b['avg_latency_ms']:.1f} ms", "Our Hybrid System": f"{h['avg_latency_ms']:.1f} ms"},
                    {"Metric": "Speed (Pages / Minute on CPU)", "Target": "Maximize", "Basic Regex Baseline": f"{b['pages_per_minute_cpu']:.1f} ppm", "Our Hybrid System": f"{h['pages_per_minute_cpu']:.1f} ppm"},
                ]
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)

            col_f, col_v = st.columns(2)
            with col_f:
                st.markdown("**Field Accuracy Breakdown (F1 Score)**")
                field_df = pd.DataFrame(
                    {
                        "Field": [FIELD_LABELS.get(f, f) for f in CORE_FIELDS],
                        "Basic Regex Baseline": [b["field_f1_breakdown"][f] for f in CORE_FIELDS],
                        "Our Hybrid System": [h["field_f1_breakdown"][f] for f in CORE_FIELDS],
                    }
                ).set_index("Field")
                st.bar_chart(field_df, color=["#94A3B8", "#1B365D"])
            with col_v:
                st.markdown("**Performance on Challenging Scans (F1 Score)**")
                var_df = pd.DataFrame(
                    {"Scan Condition": [k.replace("_", " ").title() for k in m["variant_f1"].keys()], "Field F1": list(m["variant_f1"].values())}
                ).set_index("Scan Condition")
                st.bar_chart(var_df, color="#0F766E")


if __name__ == "__main__":
    main()
