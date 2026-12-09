"""Download FUNSD and SROIE benchmark samples (with citations & licenses) for evaluation."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FUNSD_URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
HF_SROIE_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=jsdnrs%2FICDAR2019-SROIE&config=default&split=test&offset=0&length=12"
)
GITHUB_SROIE_CONTENTS = "https://api.github.com/repos/zzzDavid/ICDAR-2019-SROIE/contents/data/img"
GITHUB_SROIE_ENTITIES = "https://raw.githubusercontent.com/zzzDavid/ICDAR-2019-SROIE/master/data/key"


def download_funsd_sample(raw_dir: Path, max_test: int = 12) -> list[dict[str, object]]:
    """Download FUNSD official archive (~16 MB) and index a test subset."""
    funsd_dir = raw_dir / "funsd"
    funsd_dir.mkdir(parents=True, exist_ok=True)
    zip_marker = funsd_dir / "dataset" / "testing_data" / "images"

    if not zip_marker.exists():
        print(f"Downloading FUNSD from {FUNSD_URL} ...")
        resp = requests.get(FUNSD_URL, timeout=60)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            zf.extractall(funsd_dir)

    img_dir = funsd_dir / "dataset" / "testing_data" / "images"
    ann_dir = funsd_dir / "dataset" / "testing_data" / "annotations"
    records: list[dict[str, object]] = []

    for img_path in sorted(img_dir.glob("*.png"))[:max_test]:
        ann_path = ann_dir / f"{img_path.stem}.json"
        if not ann_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        # Extract question->answer links from FUNSD forms for qualitative/structural checks
        form_items = ann.get("form", [])
        qa_pairs: dict[str, str] = {}
        id_map = {item["id"]: item for item in form_items}
        for item in form_items:
            if item.get("label") == "question":
                q_txt = item.get("text", "").strip().lower()
                for link in item.get("linking", []):
                    target_id = link[1] if len(link) == 2 and link[0] == item["id"] else None
                    if target_id in id_map:
                        a_txt = id_map[target_id].get("text", "").strip()
                        if a_txt:
                            qa_pairs[q_txt] = a_txt
        records.append(
            {
                "id": f"funsd_{img_path.stem}",
                "dataset": "FUNSD",
                "doc_type": "form",
                "image_path": str(img_path.relative_to(PROJECT_ROOT)),
                "qa_pairs": qa_pairs,
            }
        )
    return records


def download_sroie_sample(raw_dir: Path, max_test: int = 12) -> list[dict[str, object]]:
    """Download a small SROIE receipt evaluation sample via HuggingFace or GitHub mirror."""
    sroie_dir = raw_dir / "sroie"
    sroie_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    try:
        resp = requests.get(HF_SROIE_URL, timeout=30)
        resp.raise_for_status()
        rows = resp.json().get("rows", [])
        for idx, row_wrap in enumerate(rows[:max_test]):
            row = row_wrap.get("row", {})
            img_info = row.get("image") or {}
            img_url = img_info.get("src")
            if not img_url:
                continue
            img_bytes = requests.get(img_url, timeout=30).content
            img_path = sroie_dir / f"sroie_test_{idx:02d}.jpg"
            img_path.write_bytes(img_bytes)
            entities = row.get("entities") or {}
            gt: dict[str, str] = {}
            if isinstance(entities, dict):
                for src_k, dst_k in (("company", "name"), ("date", "date"), ("address", "address")):
                    if entities.get(src_k):
                        gt[dst_k] = str(entities[src_k])
            records.append(
                {
                    "id": f"sroie_test_{idx:02d}",
                    "dataset": "SROIE",
                    "doc_type": "receipt",
                    "image_path": str(img_path.relative_to(PROJECT_ROOT)),
                    "ground_truth": gt,
                }
            )
        if records:
            return records
    except Exception as exc:
        print(f"HF SROIE fetch fallback ({exc}); trying GitHub mirror...")

    try:
        gh_list = requests.get(GITHUB_SROIE_CONTENTS, timeout=30)
        gh_list.raise_for_status()
        items = [x for x in gh_list.json() if isinstance(x, dict) and str(x.get("name", "")).lower().endswith(".jpg")]
        for idx, item in enumerate(items[:max_test]):
            dl_url = item.get("download_url")
            name = str(item.get("name"))
            if not dl_url:
                continue
            img_bytes = requests.get(dl_url, timeout=30).content
            img_path = sroie_dir / name
            img_path.write_bytes(img_bytes)

            stem = Path(name).stem
            gt = {}
            key_resp = requests.get(f"{GITHUB_SROIE_ENTITIES}/{stem}.json", timeout=20)
            if key_resp.status_code == 200:
                ent = key_resp.json()
                for src_k, dst_k in (("company", "name"), ("date", "date"), ("address", "address")):
                    if ent.get(src_k):
                        gt[dst_k] = str(ent[src_k])
            records.append(
                {
                    "id": f"sroie_{stem}",
                    "dataset": "SROIE",
                    "doc_type": "receipt",
                    "image_path": str(img_path.relative_to(PROJECT_ROOT)),
                    "ground_truth": gt,
                }
            )
    except Exception as exc:
        print(f"Warning: could not fetch SROIE sample ({exc}).")
    return records


def download_sroie_train_sample(raw_dir: Path, count: int = 12) -> int:
    """Download a disjoint slice of SROIE receipts (offset 12+) for classifier balance."""
    train_dir = raw_dir / "sroie_train"
    train_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    try:
        gh_list = requests.get(GITHUB_SROIE_CONTENTS, timeout=30)
        gh_list.raise_for_status()
        items = [x for x in gh_list.json() if isinstance(x, dict) and str(x.get("name", "")).lower().endswith(".jpg")]
        for item in items[15 : 15 + count]:
            dl_url = item.get("download_url")
            name = str(item.get("name"))
            if not dl_url:
                continue
            out = train_dir / name
            if not out.exists():
                out.write_bytes(requests.get(dl_url, timeout=30).content)
            saved += 1
    except Exception as exc:
        print(f"Warning: could not fetch SROIE train slice ({exc}).")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FUNSD and SROIE benchmark samples.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--max-samples", type=int, default=12)
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)

    funsd_records = []
    try:
        funsd_records = download_funsd_sample(args.raw_dir, max_test=args.max_samples)
    except Exception as exc:
        print(f"Warning: FUNSD download skipped ({exc}).")

    sroie_records = download_sroie_sample(args.raw_dir, max_test=args.max_samples)
    sroie_train_n = download_sroie_train_sample(args.raw_dir, count=12)

    out_manifest = {
        "funsd": funsd_records,
        "sroie": sroie_records,
    }
    manifest_file = args.processed_dir / "benchmark_samples.json"
    manifest_file.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    print(
        f"Saved FUNSD ({len(funsd_records)}) and SROIE ({len(sroie_records)} test, {sroie_train_n} train) "
        f"samples to {manifest_file}"
    )


if __name__ == "__main__":
    main()
