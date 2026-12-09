"""Evaluate Baseline vs Hybrid KYC pipeline on test set and generate docs/test_report.md."""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kyc_doc.classifier import classify_document_baseline  # noqa: E402
from kyc_doc.config import get_settings  # noqa: E402
from kyc_doc.extractor import extract_fields_baseline  # noqa: E402
from kyc_doc.ocr import run_ocr  # noqa: E402
from kyc_doc.pipeline import KYCPipeline  # noqa: E402
from kyc_doc.preprocess import preprocess_document  # noqa: E402
from kyc_doc.schemas import CORE_FIELDS  # noqa: E402
from kyc_doc.validator import validate_document_fields  # noqa: E402


def _normalize_for_match(field_name: str, val: str | None) -> str:
    if not val:
        return ""
    s = val.strip().lower()
    if field_name == "id_number":
        return re.sub(r"[^a-z0-9]", "", s)
    if field_name == "date":
        return re.sub(r"[\s\-.]+", "/", s)
    return re.sub(r"[^a-z0-9\s]", " ", s).strip()


def _token_f1(pred: str, gold: str) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    p_toks = pred.split()
    g_toks = gold.split()
    if not p_toks or not g_toks:
        return 0.0
    if len(p_toks) == 1 and len(g_toks) == 1:
        return 1.0 if p_toks[0] == g_toks[0] else 0.0

    # Multiset token overlap F1
    g_counts: dict[str, int] = {}
    for t in g_toks:
        g_counts[t] = g_counts.get(t, 0) + 1
    common = 0
    for t in p_toks:
        if g_counts.get(t, 0) > 0:
            common += 1
            g_counts[t] -= 1
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def _field_score(field_name: str, pred_val: str | None, gold_val: str | None) -> float:
    p = _normalize_for_match(field_name, pred_val)
    g = _normalize_for_match(field_name, gold_val)
    if field_name in {"id_number", "date"}:
        return 1.0 if (p and p == g) else 0.0
    return _token_f1(p, g)


def evaluate_all() -> dict[str, object]:
    settings = get_settings()
    manifest_path = settings.data_dir / "synthetic" / "manifest.json"
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_records = [r for r in records if r["split"] == "test"]

    pipeline = KYCPipeline(settings)

    # Warm up OCR engine once (simulating persistent FastAPI/Streamlit service)
    if test_records:
        _ = pipeline.process_document(PROJECT_ROOT / str(test_records[0]["image_path"]), persist=False)

    base_field_scores: dict[str, list[float]] = {f: [] for f in CORE_FIELDS}
    hyb_field_scores: dict[str, list[float]] = {f: [] for f in CORE_FIELDS}
    base_cls_correct = 0
    hyb_cls_correct = 0
    base_stp = 0
    hyb_stp = 0
    hyb_latencies_ms: list[float] = []
    base_latencies_ms: list[float] = []
    per_variant: dict[str, list[float]] = {}

    for rec in test_records:
        img_path = PROJECT_ROOT / str(rec["image_path"])
        gt = rec["ground_truth"]
        gt_type = rec["doc_type"]
        variant = str(rec.get("variant", "clean"))

        # Baseline run (no deskew/sharpen, naive keyword classifier, regex extractor)
        tb0 = time.perf_counter()
        raw_img, quality_raw = preprocess_document(img_path, min_blur_variance=0.0, max_skew_degrees=0.0)
        tokens_raw, _ = run_ocr(raw_img, engine=settings.ocr_engine, enable_telugu=False)
        b_type, _ = classify_document_baseline(tokens_raw, quality_raw.image_width, quality_raw.image_height)
        b_fields = extract_fields_baseline(tokens_raw)
        b_val_ok, _, _ = validate_document_fields(b_type, b_fields, settings.confidence_threshold, False)
        base_latencies_ms.append((time.perf_counter() - tb0) * 1000.0)
        if b_type == gt_type:
            base_cls_correct += 1
        if b_val_ok and not any(f.needs_review for f in b_fields.values()):
            base_stp += 1
        for fname in CORE_FIELDS:
            base_field_scores[fname].append(_field_score(fname, b_fields[fname].value, gt[fname]))

        # Hybrid pipeline run
        res = pipeline.process_document(img_path, filename=img_path.name, persist=False)
        hyb_latencies_ms.append(res.timings_ms.total_ms)
        if res.doc_type == gt_type:
            hyb_cls_correct += 1
        if res.status == "AUTO_APPROVED":
            hyb_stp += 1

        doc_scores: list[float] = []
        for fname in CORE_FIELDS:
            sc = _field_score(fname, res.fields[fname].value, gt[fname])
            hyb_field_scores[fname].append(sc)
            doc_scores.append(sc)
        per_variant.setdefault(variant, []).append(sum(doc_scores) / len(doc_scores))

    n = len(test_records)
    base_f1_per_field = {f: round(sum(v) / len(v), 4) for f, v in base_field_scores.items()}
    hyb_f1_per_field = {f: round(sum(v) / len(v), 4) for f, v in hyb_field_scores.items()}

    base_macro_f1 = round(sum(base_f1_per_field.values()) / len(CORE_FIELDS), 4)
    hyb_macro_f1 = round(sum(hyb_f1_per_field.values()) / len(CORE_FIELDS), 4)

    hyb_avg_ms = round(sum(hyb_latencies_ms) / n, 2)
    hyb_p95_ms = round(sorted(hyb_latencies_ms)[min(n - 1, int(0.95 * n))], 2)
    hyb_ppm = round(60000.0 / hyb_avg_ms, 2) if hyb_avg_ms > 0 else 0.0

    base_avg_ms = round(sum(base_latencies_ms) / n, 2)
    base_ppm = round(60000.0 / base_avg_ms, 2) if base_avg_ms > 0 else 0.0

    # Optional real benchmark evaluation on FUNSD + SROIE samples
    bench_file = settings.data_dir / "processed" / "benchmark_samples.json"
    bench_metrics: dict[str, object] = {}
    if bench_file.exists():
        bench = json.loads(bench_file.read_text(encoding="utf-8"))
        funsd_docs = bench.get("funsd", [])
        sroie_docs = bench.get("sroie", [])

        if funsd_docs:
            funsd_cls_ok = 0
            funsd_lat: list[float] = []
            for item in funsd_docs:
                p = PROJECT_ROOT / str(item["image_path"])
                if not p.exists():
                    continue
                res = pipeline.process_document(p, filename=p.name, persist=False)
                funsd_lat.append(res.timings_ms.total_ms)
                if res.doc_type == "form":
                    funsd_cls_ok += 1
            if funsd_lat:
                bench_metrics["funsd"] = {
                    "count": len(funsd_lat),
                    "doc_classification_accuracy": round(funsd_cls_ok / len(funsd_lat), 4),
                    "avg_latency_ms": round(sum(funsd_lat) / len(funsd_lat), 2),
                }

        if sroie_docs:
            sroie_cls_ok = 0
            sroie_lat: list[float] = []
            sroie_f1: dict[str, list[float]] = {"name": [], "date": [], "address": []}
            sroie_base_f1: dict[str, list[float]] = {"name": [], "date": [], "address": []}
            for item in sroie_docs:
                p = PROJECT_ROOT / str(item["image_path"])
                if not p.exists():
                    continue
                gt = item.get("ground_truth", {})
                # Baseline
                raw_img, _ = preprocess_document(p, min_blur_variance=0.0, max_skew_degrees=0.0)
                toks_raw, _ = run_ocr(raw_img, engine=settings.ocr_engine, enable_telugu=False)
                b_fields = extract_fields_baseline(toks_raw)
                # Hybrid
                res = pipeline.process_document(p, filename=p.name, persist=False)
                sroie_lat.append(res.timings_ms.total_ms)
                if res.doc_type == "receipt":
                    sroie_cls_ok += 1
                for fname in ("name", "date", "address"):
                    if gt.get(fname):
                        sroie_base_f1[fname].append(_field_score(fname, b_fields[fname].value, gt[fname]))
                        sroie_f1[fname].append(_field_score(fname, res.fields[fname].value, gt[fname]))
            if sroie_lat:
                hyb_sroie_fields = {k: round(sum(v) / len(v), 4) for k, v in sroie_f1.items() if v}
                base_sroie_fields = {k: round(sum(v) / len(v), 4) for k, v in sroie_base_f1.items() if v}
                bench_metrics["sroie"] = {
                    "count": len(sroie_lat),
                    "doc_classification_accuracy": round(sroie_cls_ok / len(sroie_lat), 4),
                    "baseline_field_f1": base_sroie_fields,
                    "hybrid_field_f1": hyb_sroie_fields,
                    "hybrid_mean_f1": round(sum(hyb_sroie_fields.values()) / max(1, len(hyb_sroie_fields)), 4),
                    "avg_latency_ms": round(sum(sroie_lat) / len(sroie_lat), 2),
                }

    report = {
        "test_document_count": n,
        "baseline": {
            "doc_classification_accuracy": round(base_cls_correct / n, 4),
            "field_f1_overall": base_macro_f1,
            "field_f1_breakdown": base_f1_per_field,
            "stp_rate": round(base_stp / n, 4),
            "avg_latency_ms": base_avg_ms,
            "pages_per_minute_cpu": base_ppm,
        },
        "hybrid_system": {
            "doc_classification_accuracy": round(hyb_cls_correct / n, 4),
            "field_f1_overall": hyb_macro_f1,
            "field_f1_breakdown": hyb_f1_per_field,
            "stp_rate": round(hyb_stp / n, 4),
            "avg_latency_ms": hyb_avg_ms,
            "median_latency_ms": round(statistics.median(hyb_latencies_ms), 2),
            "p95_latency_ms": hyb_p95_ms,
            "pages_per_minute_cpu": hyb_ppm,
            "under_3s_per_page_nfr_passed": hyb_p95_ms < 3000.0,
            "f1_target_085_passed": hyb_macro_f1 >= 0.85,
        },
        "variant_f1": {k: round(sum(v) / len(v), 4) for k, v in per_variant.items()},
        "external_benchmarks": bench_metrics,
    }

    metrics_path = PROJECT_ROOT / "docs" / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = f"""# PS-03 Test & Benchmark Report

Evaluated on **{n}** held-out synthetic KYC test documents (`form`, `receipt`, `id_card`, `letter`), including skewed, Gaussian-blurred, and bilingual English+Telugu stretch scans, running **100% on CPU**.

## Baseline vs. Hybrid Intelligent KYC System

| Metric | Target / NFR | Simple Baseline (Raw OCR + Regex) | Hybrid System (Deskew + RapidOCR + ML + Spatial KV) |
| --- | --- | ---: | ---: |
| **Document Classification Accuracy** | High accuracy across 4 types | {report['baseline']['doc_classification_accuracy']:.2%} | **{report['hybrid_system']['doc_classification_accuracy']:.2%}** |
| **Overall Field-level F1** | `>= 0.85` | {base_macro_f1:.4f} | **{hyb_macro_f1:.4f}** |
| `name` F1 | — | {base_f1_per_field['name']:.4f} | **{hyb_f1_per_field['name']:.4f}** |
| `date` F1 | — | {base_f1_per_field['date']:.4f} | **{hyb_f1_per_field['date']:.4f}** |
| `id_number` F1 | — | {base_f1_per_field['id_number']:.4f} | **{hyb_f1_per_field['id_number']:.4f}** |
| `address` F1 | — | {base_f1_per_field['address']:.4f} | **{hyb_f1_per_field['address']:.4f}** |
| **Straight-Through Processing (STP) Rate** | Maximize safe automation | {report['baseline']['stp_rate']:.2%} | **{report['hybrid_system']['stp_rate']:.2%}** |
| **Avg Latency per Page (CPU)** | `< 3,000 ms` | {base_avg_ms:.1f} ms | **{hyb_avg_ms:.1f} ms** |
| **P95 Latency per Page (CPU)** | `< 3,000 ms` | — | **{hyb_p95_ms:.1f} ms** |
| **Throughput (Pages / Min on CPU)** | Maximize | {base_ppm:.1f} ppm | **{hyb_ppm:.1f} ppm** |

## Breakdown by Scan Condition (Stretch Evaluation)

| Scan Variant | Mean Field-level F1 |
| --- | ---: |
"""
    for var_name, score in report["variant_f1"].items():
        md += f"| `{var_name}` | {score:.4f} |\n"

    if bench_metrics:
        md += "\n## External Benchmark Sample Evaluation (FUNSD & SROIE)\n\n"
        if "funsd" in bench_metrics:
            fm = bench_metrics["funsd"]
            md += (
                f"- **FUNSD ({fm['count']} test forms)**: "
                f"Document classification accuracy = **{fm['doc_classification_accuracy']:.2%}**, "
                f"Avg CPU latency = **{fm['avg_latency_ms']:.1f} ms/page**\n"
            )
        if "sroie" in bench_metrics:
            sm = bench_metrics["sroie"]
            md += (
                f"- **SROIE ({sm['count']} test receipts)**: "
                f"Document classification accuracy = **{sm['doc_classification_accuracy']:.2%}**, "
                f"Mean Field F1 (name/date/address) = **{sm['hybrid_mean_f1']:.4f}** "
                f"(vs baseline `{sm['baseline_field_f1']}`), "
                f"Avg CPU latency = **{sm['avg_latency_ms']:.1f} ms/page**\n"
            )

    report_md_path = PROJECT_ROOT / "docs" / "test_report.md"
    report_md_path.write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate_all()
