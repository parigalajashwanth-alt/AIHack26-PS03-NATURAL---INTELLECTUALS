# System Architecture (PS-03: Intelligent KYC Document Processing)

![Architecture Diagram](architecture.svg)

## End-to-End Data Flow

```mermaid
flowchart LR
    A["Input Scan\n(Form / Receipt / ID Card / Letter)"] --> B["OpenCV Preprocessor\nDeskew + Blur Check + CLAHE + Sharpen"]
    B --> C["CPU OCR\nRapidOCR (ONNXRuntime) + Optional Telugu Pass"]
    C --> D["Document Classifier\nTF-IDF + Geometric Layout Features"]
    C --> E["Hybrid Field Extractor\nSpatial KV + Regex + ML Ranker"]
    D --> E
    E --> F["Validation & Confidence Gate\nDates, PAN/Aadhaar Verhoeff, Cross-Field, Threshold >= 0.80"]
    F -->|All Valid & High Conf| G["AUTO_APPROVED\nStraight-Through Processing (STP)"]
    F -->|Flagged Field / Low Conf| H["NEEDS_REVIEW Queue\nHighlighted Image Region + Zoomed Crop"]
    H -->|Reviewer Correction| I["Audit Trail Store\nSQLite + Masked audit_trail.jsonl"]
    G --> I
```

## Key Design Decisions for CPU Constraints (`< 3s/page`)

1. **Zero-GPU Inference Stack**: Uses `rapidocr-onnxruntime` (ONNX CPU inference) paired with compact `scikit-learn` TF-IDF + layout models (`< 5 MB` each), avoiding heavy multi-hundred-MB transformer execution bottlenecks on standard laptops.
2. **Preprocessing for Challenging Scans**: Connected-text-band `minAreaRect` skew estimation + Laplacian blur detection ensure tilted (`±25°`) and slightly blurred scans are corrected in `< 40 ms` before OCR.
3. **BFSI Security & Compliance**: `PIIMaskingLogFilter` intercepts every log handler and `AuditStore` masks sensitive ID/phone digits across UI tables, JSON outputs, annotated overlays, and immutable audit logs.
