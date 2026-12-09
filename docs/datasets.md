# Datasets & Attribution

In compliance with the hackathon ground rules, every external dataset and synthetic generator used in this project is documented and cited below. No real customer IDs or sensitive personal documents are included in this repository.

## 1. FUNSD (Form Understanding in Noisy Scanned Documents)
- **Role**: Benchmark dataset for `form` document layout understanding, key-value extraction testing, and document classification validation.
- **Source Link**: https://guillaumejaume.github.io/FUNSD/ (`https://guillaumejaume.github.io/FUNSD/dataset.zip`)
- **Paper / Citation**: Guillaume Jaume, Hazim Kemal Ekenel, Jean-Philippe Thiran, *"FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents"*, ICDAR-OST 2019.
- **License**: Research / Non-commercial academic benchmark dataset (see official FUNSD page for terms).
- **Local Script**: `python scripts/download_datasets.py` downloads and indexes a lightweight test subset into `data/raw/funsd` and `data/processed/benchmark_samples.json`.

## 2. ICDAR 2019 SROIE (Scanned Receipts OCR and Information Extraction)
- **Role**: Benchmark dataset for `receipt` document classification and extraction (`name`/company, `date`, `address`).
- **Source Link**: https://rrc.cvc.uab.es/?ch=13 (sample mirror via `https://github.com/zzzDavid/ICDAR-2019-SROIE`)
- **Paper / Citation**: Zheng Huang et al., *"ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction"*, ICDAR 2019.
- **License**: Research / Competition dataset (MIT-licensed mirror scripts; dataset used strictly for benchmark evaluation).
- **Local Script**: `python scripts/download_datasets.py` fetches 10 SROIE test receipts + entity ground truths into `data/raw/sroie`.

## 3. Team-Generated Synthetic KYC Dataset (No Real IDs)
- **Role**: Covers all 4 target KYC classes (`form`, `receipt`, `id_card`, `letter`) plus stretch conditions (`skewed`, `blurred`, `skewed_and_blurred`, `telugu_bilingual`, and validation failure `edge_cases`).
- **Privacy Guarantee**: 100% programmatically generated fake names, fake addresses, synthetic PAN numbers, and synthetic Aadhaar numbers generated with valid Verhoeff check digits (except deliberate negative checksum test cases). Every ID card bears a visible `SYNTHETIC` / `SAMPLE` watermark.
- **Generator Script**: `python scripts/generate_synthetic_data.py --seed 42`
- **Split Sizes**: 40 training documents (10 per class) + 32 held-out test documents (8 per class, including tilted/blurred/Telugu variants) + 3 validation/review-queue edge cases.
