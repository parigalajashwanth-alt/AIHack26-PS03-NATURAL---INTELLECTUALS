"""Train CPU document classifier and ML field ranker models (<10 MB total)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kyc_doc.classifier import compute_layout_features, train_document_classifier  # noqa: E402
from kyc_doc.config import get_settings  # noqa: E402
from kyc_doc.extractor import _group_tokens_by_line, train_field_ranker  # noqa: E402
from kyc_doc.ocr import run_ocr  # noqa: E402
from kyc_doc.preprocess import preprocess_document  # noqa: E402


def _norm_str(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _label_line_against_gt(line_text: str, gt: dict[str, str]) -> str:
    norm_line = _norm_str(line_text)
    if not norm_line:
        return "other"
    for fname in ("id_number", "date", "name", "address"):
        gt_val = gt.get(fname, "")
        if not gt_val:
            continue
        norm_gt = _norm_str(gt_val)
        if norm_gt and (norm_gt in norm_line or (fname == "address" and any(part in norm_line for part in (_norm_str(p) for p in gt_val.split(",") if len(p.strip()) >= 5)))):
            return fname
    return "other"


def main() -> None:
    settings = get_settings()
    manifest_path = settings.data_dir / "synthetic" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run scripts/generate_synthetic_data.py first: missing {manifest_path}")

    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_records = [r for r in records if r["split"] == "train"]

    doc_texts: list[str] = []
    doc_layouts: list[np.ndarray] = []
    doc_labels: list[str] = []

    field_samples: list[tuple[str, list[int], int, int, str, str, str]] = []

    print(f"Extracting OCR training features from {len(train_records)} training documents...")
    for rec in train_records:
        img_path = PROJECT_ROOT / str(rec["image_path"])
        clean_img, quality = preprocess_document(img_path)
        tokens, _ = run_ocr(clean_img, engine=settings.ocr_engine, enable_telugu=False)

        doc_texts.append(" ".join(t.text for t in tokens))
        doc_layouts.append(compute_layout_features(tokens, quality.image_width, quality.image_height))
        doc_labels.append(str(rec["doc_type"]))

        lines = _group_tokens_by_line(tokens)
        line_texts = [" ".join(t.text for t in ln) for ln in lines]
        gt = rec["ground_truth"]
        for i, ln in enumerate(lines):
            bbox = [
                min(t.bbox[0] for t in ln),
                min(t.bbox[1] for t in ln),
                max(t.bbox[2] for t in ln),
                max(t.bbox[3] for t in ln),
            ]
            prev_txt = line_texts[i - 1] if i > 0 else ""
            lbl = _label_line_against_gt(line_texts[i], gt)
            field_samples.append(
                (line_texts[i], bbox, quality.image_width, quality.image_height, str(rec["doc_type"]), prev_txt, lbl)
            )

    # Also include disjoint FUNSD official training_data forms & SROIE training receipts (items 10..20 via raw dir if present)
    funsd_train_imgs = sorted((settings.data_dir / "raw" / "funsd" / "dataset" / "training_data" / "images").glob("*.png"))[:12]
    if funsd_train_imgs:
        print(f"Adding {len(funsd_train_imgs)} FUNSD training forms to document classifier training...")
        for img_path in funsd_train_imgs:
            clean_img, quality = preprocess_document(img_path)
            tokens, _ = run_ocr(clean_img, engine=settings.ocr_engine, enable_telugu=False)
            doc_texts.append(" ".join(t.text for t in tokens))
            doc_layouts.append(compute_layout_features(tokens, quality.image_width, quality.image_height))
            doc_labels.append("form")

    sroie_train_imgs = sorted((settings.data_dir / "raw" / "sroie_train").glob("*.jpg"))[:12]
    if sroie_train_imgs:
        print(f"Adding {len(sroie_train_imgs)} SROIE training receipts to document classifier training...")
        for img_path in sroie_train_imgs:
            clean_img, quality = preprocess_document(img_path)
            tokens, _ = run_ocr(clean_img, engine=settings.ocr_engine, enable_telugu=False)
            doc_texts.append(" ".join(t.text for t in tokens))
            doc_layouts.append(compute_layout_features(tokens, quality.image_width, quality.image_height))
            doc_labels.append("receipt")

    doc_clf_path = settings.model_dir / "doc_classifier.joblib"
    field_ranker_path = settings.model_dir / "field_ranker.joblib"

    train_document_classifier(doc_texts, doc_layouts, doc_labels, doc_clf_path)
    train_field_ranker(field_samples, field_ranker_path)  # type: ignore[arg-type]

    doc_size_kb = doc_clf_path.stat().st_size / 1024.0
    field_size_kb = field_ranker_path.stat().st_size / 1024.0
    print(f"Saved {doc_clf_path.name} ({doc_size_kb:.1f} KB) and {field_ranker_path.name} ({field_size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
