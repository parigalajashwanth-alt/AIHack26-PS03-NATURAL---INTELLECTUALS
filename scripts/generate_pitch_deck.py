"""Generate a clean 5-slide hackathon pitch deck PDF in docs/pitch_deck.pdf."""

from __future__ import annotations

import json
from pathlib import Path

from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _slide_header(pdf: FPDF, slide_num: int, title: str, subtitle: str) -> None:
    pdf.set_fill_color(18, 44, 88)
    pdf.rect(0, 0, 297, 36, style="F")
    pdf.set_xy(14, 7)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(230, 10, title)

    pdf.set_xy(252, 8)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(250, 204, 21)
    pdf.cell(32, 8, f"SLIDE {slide_num} / 5", align="R")

    pdf.set_xy(14, 20)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(260, 8, subtitle)


def _bullet_card(pdf: FPDF, x: float, y: float, w: float, h: float, heading: str, bullets: list[str], accent: tuple[int, int, int] = (29, 78, 216)) -> None:
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(x, y, w, h, style="DF")
    pdf.set_fill_color(*accent)
    pdf.rect(x, y, 4, h, style="F")

    pdf.set_xy(x + 9, y + 6)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(w - 14, 8, heading)

    cur_y = y + 16
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(51, 65, 85)
    for b in bullets:
        pdf.set_xy(x + 9, cur_y)
        pdf.multi_cell(w - 14, 6.2, f"- {b}")
        cur_y = pdf.get_y() + 2


def build_pitch_deck(output_pdf: Path) -> Path:
    metrics_path = PROJECT_ROOT / "docs" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    hyb = metrics.get("hybrid_system", {})
    base = metrics.get("baseline", {})

    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)

    # Slide 1: Problem & Solution Overview
    pdf.add_page()
    _slide_header(
        pdf,
        1,
        "Intelligent KYC Document Processing (PS-03)",
        "Team NATURAL---INTELLECTUALS | GPCET | Theme 1: BFSI & FinTech | 100% CPU-Only Open Source",
    )
    _bullet_card(
        pdf,
        14,
        46,
        130,
        128,
        "Problem: Manual KYC Bottlenecks",
        [
            "Banks process lakhs of KYC forms, receipts, ID cards, and letters manually.",
            "Manual entry is slow, error-prone, and lacks consistent audit trails.",
            "Scanned submissions frequently suffer from skew, blur, and mixed scripts.",
            "Compliance requires strict PII masking in UI displays and application logs.",
        ],
        accent=(194, 65, 12),
    )
    _bullet_card(
        pdf,
        153,
        46,
        130,
        128,
        "Our Solution: Automated STP + Review",
        [
            "Classifies 4 document types (form, receipt, id_card, letter) on CPU.",
            "Extracts name, date, ID number, and address into masked structured JSON.",
            "Validates formats (incl. Aadhaar Verhoeff checksum) & cross-field logic.",
            "Routes low-confidence cases to a highlighted Human Review Queue with audit log.",
        ],
        accent=(21, 128, 61),
    )
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(14, 181, 269, 17, style="DF")
    pdf.set_xy(18, 184)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(27, 54, 93)
    pdf.cell(
        261,
        5,
        "Team NATURAL---INTELLECTUALS (GPCET) | Lead: Jaswanth (24ATA05243) | Bhargav (24ATA05259) | Rahul (24ATA05289)",
    )
    pdf.set_xy(18, 190)
    pdf.cell(
        261,
        5,
        "Yogesh (24ATA05274) | Srishanth (24ATA05258) | Fareed (24ATA05262) | Hemanth (24ATA05267)",
    )

    # Slide 2: Architecture & CPU Stack
    pdf.add_page()
    _slide_header(
        pdf,
        2,
        "CPU-First Architecture & Open-Source Stack",
        "Zero-GPU design delivering under 3 seconds per page on standard laptops",
    )
    _bullet_card(
        pdf,
        14,
        46,
        269,
        62,
        "End-to-End Processing Pipeline",
        [
            "1. OpenCV Preprocessor -> Resolution norm + connected-line skew correction + Laplacian blur detection + CLAHE sharpening.",
            "2. RapidOCR (ONNXRuntime CPU) + reading-order line grouping + optional Tesseract Telugu stretch pass.",
            "3. TF-IDF + Geometric Layout Doc Classifier + Spatial Key-Value & Trained ML Field Ranker (< 50 KB weights).",
        ],
    )
    _bullet_card(
        pdf,
        14,
        116,
        130,
        74,
        "Validation & Confidence Gate",
        [
            "Mandatory field presence & calendar date bounds.",
            "PAN holder-type regex & Aadhaar Verhoeff check.",
            "Cross-field checks (Name != ID, Name != Address).",
            "Confidence < 0.80 routes cleanly to Review Queue.",
        ],
        accent=(29, 78, 216),
    )
    _bullet_card(
        pdf,
        153,
        116,
        130,
        74,
        "Production Interfaces",
        [
            "FastAPI REST API (/process, /queue, /review, /audit).",
            "Streamlit Reviewer Workbench with zoomed crops.",
            "SQLite + append-only masked JSONL audit storage.",
            "PIIMaskingLogFilter scrubbing raw numbers in logs.",
        ],
        accent=(15, 118, 110),
    )

    # Slide 3: Compliance, Masking & Human-in-the-Loop
    pdf.add_page()
    _slide_header(
        pdf,
        3,
        "BFSI Compliance: Masking, Highlighting & Audit Trail",
        "Designed for zero PII leakage and full regulatory traceability",
    )
    _bullet_card(
        pdf,
        14,
        46,
        130,
        142,
        "PII Masking Everywhere",
        [
            "Sensitive IDs masked in UI tables, JSON & overlays (e.g., XXXX XXXX 9012, XXXXXX234F).",
            "Custom PIIMaskingLogFilter intercepts every log message before console or file emission.",
            "Audit trail stores old_value_masked and new_value_masked only.",
        ],
        accent=(180, 83, 9),
    )
    _bullet_card(
        pdf,
        153,
        46,
        130,
        142,
        "Highlighted Human Review Queue",
        [
            "Low-confidence or failed-rule fields highlighted directly on the scan (red-orange bbox).",
            "Reviewers inspect a zoomed-in crop of the exact flagged region before approving.",
            "Every correction updates validation state and writes an immutable audit event.",
        ],
        accent=(29, 78, 216),
    )

    # Slide 4: Measured Benchmark Results
    pdf.add_page()
    _slide_header(
        pdf,
        4,
        "Benchmark Results (CPU-Only Laptop Evaluation)",
        "Measured against Simple Raw-OCR + Regex Baseline on held-out test set & external benchmarks",
    )
    _bullet_card(
        pdf,
        14,
        46,
        130,
        142,
        "Hybrid System vs. Baseline",
        [
            f"Doc Classification Acc: {hyb.get('doc_classification_accuracy', 0):.1%} (Baseline: {base.get('doc_classification_accuracy', 0):.1%})",
            f"Overall Field-level F1: {hyb.get('field_f1_overall', 0):.4f} vs Target >= 0.85 (Baseline: {base.get('field_f1_overall', 0):.4f})",
            f"Straight-Through (STP) Rate: {hyb.get('stp_rate', 0):.1%} (Baseline: {base.get('stp_rate', 0):.1%})",
            f"Avg CPU Latency: {hyb.get('avg_latency_ms', 0):.0f} ms/page (< 3,000 ms target)",
            f"Throughput: {hyb.get('pages_per_minute_cpu', 0):.1f} pages/minute on CPU",
        ],
        accent=(21, 128, 61),
    )
    var_f1 = metrics.get("variant_f1", {})
    ext = metrics.get("external_benchmarks", {})
    sroie = ext.get("sroie", {})
    funsd = ext.get("funsd", {})
    _bullet_card(
        pdf,
        153,
        46,
        130,
        142,
        "Stretch & External Benchmarks",
        [
            f"Skewed Scans F1: {var_f1.get('skewed', 0):.4f} | Blurred Scans F1: {var_f1.get('blurred', 0):.4f}",
            f"Skewed + Blurred F1: {var_f1.get('skewed_and_blurred', 0):.4f}",
            f"FUNSD Forms ({funsd.get('count', 0)} docs): {funsd.get('doc_classification_accuracy', 0):.1%} type acc",
            f"SROIE Receipts ({sroie.get('count', 0)} docs): {sroie.get('doc_classification_accuracy', 0):.1%} type acc, {sroie.get('hybrid_mean_f1', 0):.4f} mean F1",
        ],
        accent=(29, 78, 216),
    )

    # Slide 5: Demo Flow & Future Roadmap
    pdf.add_page()
    _slide_header(
        pdf,
        5,
        "Live Demo Flow & Roadmap",
        "Ready for immediate branch deployment on standard CPU hardware",
    )
    _bullet_card(
        pdf,
        14,
        46,
        130,
        142,
        "2-Minute Demo Walkthrough",
        [
            "Upload clean & skewed/blurred synthetic IDs, forms, receipts, and letters.",
            "Show sub-3-second CPU processing, masked JSON, and Verhoeff Aadhaar validation.",
            "Open Human Review Queue on an invalid-ID edge case with highlighted region crop.",
            "Submit correction -> verify immutable masked Audit Trail & zero raw PII in logs.",
        ],
        accent=(15, 118, 110),
    )
    _bullet_card(
        pdf,
        153,
        46,
        130,
        142,
        "Next Steps (Post-Hackathon)",
        [
            "Add quantized ONNX LayoutLMv3-tiny encoder for complex multi-column forms.",
            "Expand multilingual regional KYC OCR models (Telugu, Hindi, Tamil).",
            "Integrate Core Banking webhook & tamper-evident cryptographic audit hashing.",
        ],
        accent=(29, 78, 216),
    )

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_pdf))
    print(f"Generated 5-slide pitch deck at {output_pdf}")
    return output_pdf


if __name__ == "__main__":
    build_pitch_deck(PROJECT_ROOT / "docs" / "pitch_deck.pdf")
