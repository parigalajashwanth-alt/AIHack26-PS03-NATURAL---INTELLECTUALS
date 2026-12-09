# PS-03 Test & Benchmark Report

Evaluated on **32** held-out synthetic KYC test documents (`form`, `receipt`, `id_card`, `letter`), including skewed, Gaussian-blurred, and bilingual English+Telugu stretch scans, running **100% on CPU**.

## Baseline vs. Hybrid Intelligent KYC System

| Metric | Target / NFR | Simple Baseline (Raw OCR + Regex) | Hybrid System (Deskew + RapidOCR + ML + Spatial KV) |
| --- | --- | ---: | ---: |
| **Document Classification Accuracy** | High accuracy across 4 types | 100.00% | **100.00%** |
| **Overall Field-level F1** | `>= 0.85` | 0.7615 | **0.9781** |
| `name` F1 | — | 0.5719 | **0.9375** |
| `date` F1 | — | 0.9688 | **1.0000** |
| `id_number` F1 | — | 1.0000 | **1.0000** |
| `address` F1 | — | 0.5055 | **0.9749** |
| **Straight-Through Processing (STP) Rate** | Maximize safe automation | 59.38% | **96.88%** |
| **Avg Latency per Page (CPU)** | `< 3,000 ms` | 516.9 ms | **631.8 ms** |
| **P95 Latency per Page (CPU)** | `< 3,000 ms` | — | **974.4 ms** |
| **Throughput (Pages / Min on CPU)** | Maximize | 116.1 ppm | **95.0 ppm** |

## Breakdown by Scan Condition (Stretch Evaluation)

| Scan Variant | Mean Field-level F1 |
| --- | ---: |
| `clean` | 0.9861 |
| `skewed` | 0.9875 |
| `blurred` | 0.9911 |
| `skewed_and_blurred` | 0.9399 |
| `telugu_bilingual` | 0.9375 |

## External Benchmark Sample Evaluation (FUNSD & SROIE)

- **FUNSD (10 test forms)**: Document classification accuracy = **100.00%**, Avg CPU latency = **1356.4 ms/page**
- **SROIE (10 test receipts)**: Document classification accuracy = **100.00%**, Mean Field F1 (name/date/address) = **0.3800** (vs baseline `{'name': 0.0, 'date': 0.5, 'address': 0.0}`), Avg CPU latency = **1420.5 ms/page**
