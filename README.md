# AIHack26-PS03-NATURAL---INTELLECTUALS

**Problem Statement:** `PS-03` — **Intelligent KYC Document Processing** (Theme 1 · BFSI & FinTech)  
**GitHub Repository:** https://github.com/parigalajashwanth-alt/AIHack26-PS03-NATURAL---INTELLECTUALS

---

## Team Details — `NATURAL---INTELLECTUALS` (GPCET)

| Role | Name | Roll No. | College |
| --- | --- | --- | --- |
| **Team Lead** | Jaswanth | `24ATA05243` | GPCET |
| Member | Bhargav | `24ATA05259` | GPCET |
| Member | Rahul | `24ATA05289` | GPCET |
| Member | Yogesh | `24ATA05274` | GPCET |
| Member | Srishanth | `24ATA05258` | GPCET |
| Member | Fareed | `24ATA05262` | GPCET |
| Member | Hemanth | `24ATA05267` | GPCET |

---

## Solution Overview

Banks manually verify lakhs of KYC forms, receipts, ID cards, and verification letters, leading to slow turnarounds and data-entry errors. Our **100% CPU-only, open-source** KYC processing pipeline automates intake, reading, extraction, validation, PII masking, and human-in-the-loop review:

- **Document Classification (`form`, `receipt`, `id_card`, `letter`)**: Trained `TF-IDF + Geometric Layout` LogisticRegression classifier (`models/doc_classifier.joblib`, ~29 KB).
- **Resilient Scan Preprocessing (Stretch)**: OpenCV connected-text-band `minAreaRect` skew correction (`±25°`), Laplacian blur detection, CLAHE normalization, and unsharp masking.
- **CPU-Fast OCR + Telugu Stretch Support**: `RapidOCR` (ONNXRuntime CPU) with reading-order line grouping plus optional `Tesseract` (`tel+eng`) Telugu text extraction.
- **Hybrid Structured Extraction**: Spatial key-value pairing (inline, right-adjacent, multi-line address merging) combined with a trained char-ngram + positional ML field ranker (`models/field_ranker.joblib`, ~23 KB) extracting `name`, `date`, `id_number`, and `address` with pixel bounding boxes.
- **BFSI Validation Rules Engine**: Mandatory field checks, multi-format calendar date validation, PAN holder-type regex, **12-digit Aadhaar Verhoeff checksum validation**, and cross-field consistency checks.
- **PII Masking & Audit Trail**: Masks sensitive numbers across UI tables, JSON outputs, annotated bounding-box tags, and application logs via `PIIMaskingLogFilter`. Every reviewer correction is stored in SQLite + append-only `audit_trail.jsonl` using masked values only.
- **Highlighted Human Review Queue**: Low-confidence (`< 0.80`) or failed-validation scans route to `NEEDS_REVIEW` with flagged bounding boxes highlighted and zoomed region crops in the Streamlit workbench.

---

## Architecture

![Architecture Diagram](docs/architecture.svg)

See [docs/architecture.md](docs/architecture.md) for full data-flow details and Mermaid specification.

---

## Folder Structure

```text
├── app/
│   ├── api.py                   # FastAPI REST backend (/process, /queue, /review, /audit, /metrics)
│   └── streamlit_app.py         # Streamlit Reviewer Workbench & Operations Dashboard
├── src/kyc_doc/
│   ├── config.py                # Environment-driven configuration (.env)
│   ├── schemas.py               # Pydantic data contracts
│   ├── preprocess.py            # OpenCV skew deskewing, blur detection & sharpening
│   ├── ocr.py                   # RapidOCR ONNX CPU + reading-order + optional Telugu OCR
│   ├── classifier.py            # TF-IDF + layout document classifier + keyword baseline
│   ├── extractor.py             # Spatial KV + ML field ranker + regex baseline
│   ├── validator.py             # Mandatory, date, PAN/Aadhaar Verhoeff, cross-field rules
│   ├── pii_masking.py           # Number masking + PIIMaskingLogFilter
│   ├── audit.py                 # SQLite + masked JSONL audit store
│   └── pipeline.py              # End-to-end orchestrator + annotated overlay renderer
├── scripts/
│   ├── generate_synthetic_data.py
│   ├── download_datasets.py
│   ├── train_models.py
│   ├── evaluate.py
│   ├── generate_demo_screenshots.py
│   └── generate_pitch_deck.py
├── notebooks/
│   └── 01_training_and_evaluation.ipynb
├── docs/
│   ├── architecture.md & architecture.svg
│   ├── datasets.md
│   ├── test_report.md & metrics.json
│   ├── pitch_deck.pdf
│   └── screenshots/
├── models/
├── tests/
├── .env.example
└── requirements.txt
```

---

## Setup & Run Instructions (CPU Laptop)

### 1. Create virtual environment & install dependencies

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**Optional Telugu OCR setup (Stretch goal):**
- **macOS:** `brew install tesseract`, plus either `brew install tesseract-lang` or download `tel.traineddata` from `tesseract-ocr/tessdata_fast` into `/opt/homebrew/share/tessdata/tel.traineddata`.
- **Windows:** Install Tesseract OCR (add `C:\Program Files\Tesseract-OCR` to `PATH`) and select **Telugu (`tel`)** during setup, or place `tel.traineddata` from `tesseract-ocr/tessdata_fast` into `C:\Program Files\Tesseract-OCR\tessdata\tel.traineddata`.

### 2. Generate synthetic KYC data, download benchmark samples, train & evaluate

```bash
python scripts/generate_synthetic_data.py
python scripts/download_datasets.py --max-samples 10
python scripts/train_models.py
python scripts/evaluate.py
```

### 3. Run unit & API integration tests

```bash
pytest tests -v
```

### 4. Launch UI & API

**Streamlit Reviewer Workbench (single-command demo):**
```bash
streamlit run app/streamlit_app.py
```

**FastAPI REST API (optional separate backend):**
```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

---

## Benchmark & Test Report

Measured on **32** held-out synthetic KYC documents (`form`, `receipt`, `id_card`, `letter`, including skewed, Gaussian-blurred, and bilingual Telugu scans) plus **FUNSD (10)** and **SROIE (10)** external benchmark samples on CPU:

| Metric | Target / NFR | Simple Baseline | Hybrid System |
| --- | --- | ---: | ---: |
| **Doc Classification Accuracy (Test / FUNSD / SROIE)** | High across 4 types | 100.0% / — / — | **100.0% / 100.0% / 100.0%** |
| **Overall Field-level F1** | `>= 0.85` | 0.7615 | **0.9781** |
| **Straight-Through Processing (STP) Rate** | Maximize safe automation | 59.38% | **96.88%** |
| **Avg / P95 CPU Latency** | `< 3,000 ms` | 516.9 ms / — | **631.8 ms / 974.4 ms** |
| **Throughput (CPU)** | Maximize | 116.1 ppm | **95.0 ppm** |

Full per-field breakdown (`name`: 0.9375, `date`: 1.0000, `id_number`: 1.0000, `address`: 0.9749) and scan condition results are in [docs/test_report.md](docs/test_report.md) and [docs/metrics.json](docs/metrics.json).

---

## Sample Annotated Outputs & Review Queue Screenshots

| Skewed ID Card (Deskewed + Masked) | Bilingual Telugu Form |
| --- | --- |
| ![Skewed ID Card](docs/screenshots/01_skewed_id_card_annotated.png) | ![Bilingual Form](docs/screenshots/02_bilingual_form_annotated.png) |

| Flagged Aadhaar Checksum (Review Queue) | Receipt Extraction |
| --- | --- |
| ![Review Queue Flagged](docs/screenshots/03_review_queue_flagged_id.png) | ![Receipt Annotated](docs/screenshots/04_receipt_annotated.png) |

---

## Datasets & Pitch Deck

- Dataset sources, citations, and licenses: [docs/datasets.md](docs/datasets.md)
- 5-slide pitch deck PDF: [docs/pitch_deck.pdf](docs/pitch_deck.pdf)
- Training & evaluation notebook: [notebooks/01_training_and_evaluation.ipynb](notebooks/01_training_and_evaluation.ipynb)
