"""Generate sample annotated screenshots in docs/screenshots/ for README and presentation."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kyc_doc.pipeline import KYCPipeline, render_annotated_document  # noqa: E402


def main() -> None:
    out_dir = PROJECT_ROOT / "docs" / "screenshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = KYCPipeline()

    samples = [
        (PROJECT_ROOT / "data" / "synthetic" / "test" / "test_id_card_04_skewed.png", "01_skewed_id_card_annotated.png", None),
        (PROJECT_ROOT / "data" / "synthetic" / "test" / "test_form_07_telugu_bilingual.png", "02_bilingual_form_annotated.png", None),
        (PROJECT_ROOT / "data" / "synthetic" / "edge_cases" / "edge_invalid_aadhaar_checksum.png", "03_review_queue_flagged_id.png", "id_number"),
        (PROJECT_ROOT / "data" / "synthetic" / "test" / "test_receipt_00_clean.png", "04_receipt_annotated.png", None),
    ]

    for src_path, out_name, highlight in samples:
        if not src_path.exists():
            continue
        res = pipeline.process_document(src_path, filename=src_path.name, persist=True)
        if res.image_path and Path(res.image_path).exists():
            clean_img = cv2.imread(res.image_path, cv2.IMREAD_COLOR)
            if clean_img is not None:
                rendered = render_annotated_document(
                    clean_img,
                    res.fields,
                    telugu_fields=res.telugu_fields,
                    highlight_field=highlight,
                )
                cv2.imwrite(str(out_dir / out_name), rendered)
                print(f"Saved screenshot {out_name} (status={res.status}, latency={res.timings_ms.total_ms:.1f}ms)")


if __name__ == "__main__":
    main()
