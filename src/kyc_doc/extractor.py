"""Field extraction (name, date, id_number, address) with spatial KV pairing + CPU ML ranker + baseline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .pii_masking import mask_field_for_display
from .schemas import CORE_FIELDS, DocumentType, ExtractedField, OCRToken

_DATE_PATTERNS = (
    re.compile(r"(?<!\d)\d{1,2}[/\-.]\d{1,2}[/\-.](?:19|20)\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[/\-.]\d{1,2}[/\-.]\d{1,2}(?!\d)"),
    re.compile(
        r"\b\d{1,2}[\s\-]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,\-]+(?:19|20)\d{2}\b",
        re.IGNORECASE,
    ),
)

_PAN_SEARCH_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_PAN_OCR_FUZZY_RE = re.compile(r"\b[A-Z0-9]{5}[0-9OISBZ]{4}[A-Z]\b")
_AADHAAR_SEARCH_RE = re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")
_PASSPORT_SEARCH_RE = re.compile(r"\b[A-Z]\d{7}\b")
_VOTER_SEARCH_RE = re.compile(r"\b[A-Z]{3}\d{7}\b")
_DL_SEARCH_RE = re.compile(r"\b[A-Z]{2}\d{2}[\s\-]?(?:19|20)\d{2}\d{6,7}\b")
_REF_ID_SEARCH_RE = re.compile(
    r"\b(?:INV|REC|TXN|BILL|REF|KYC|FORM|APP|ACC)[-/ ]?(?=[A-Z0-9\-/]*\d.*\d)[A-Z0-9][A-Z0-9\-/]{2,18}\b",
    re.IGNORECASE,
)
_PIN_RE = re.compile(r"\b[1-9]\d{5}\b")

_FIELD_LABELS: dict[str, tuple[str, ...]] = {
    "name": (
        "applicant name",
        "full name",
        "customer name",
        "account holder",
        "holder name",
        "cardholder",
        "candidate name",
        "billed to",
        "received from",
        "name of applicant",
        "name",
    ),
    "date": (
        "date of birth",
        "birth date",
        "d.o.b",
        "dob",
        "issue date",
        "issued on",
        "receipt date",
        "invoice date",
        "bill date",
        "txn date",
        "dated",
        "date",
    ),
    "id_number": (
        "permanent account number",
        "pan number",
        "pan no",
        "pan",
        "aadhaar number",
        "aadhaar no",
        "aadhaar",
        "aadhar",
        "uid no",
        "uid",
        "id number",
        "id no",
        "kyc id",
        "card no",
        "passport no",
        "voter id",
        "dl no",
        "receipt no",
        "invoice no",
        "bill no",
        "reference no",
        "ref no",
        "txn id",
        "customer id",
        "account no",
    ),
    "address": (
        "permanent address",
        "correspondence address",
        "residential address",
        "current address",
        "mailing address",
        "address",
        "addr",
        "residing at",
    ),
}

_HEADER_NOISE = (
    "government of india",
    "income tax department",
    "unique identification",
    "permanent account number",
    "kyc application",
    "identity card",
    "verification letter",
    "official receipt",
    "official payment",
    "tax invoice",
    "sample photo",
    "synthetic",
)

_ADDRESS_CUES = (
    "road",
    "rd",
    "street",
    "st",
    "lane",
    "jalan",
    "taman",
    "bandar",
    "lorong",
    "lot ",
    "level ",
    "nagar",
    "colony",
    "flat",
    "floor",
    "sector",
    "plot",
    "apt",
    "hyderabad",
    "bengaluru",
    "bangalore",
    "mumbai",
    "delhi",
    "chennai",
    "pune",
    "kolkata",
    "telangana",
    "maharashtra",
    "karnataka",
    "selangor",
    "johor",
    "malaysia",
    "india",
)

_NON_ADDRESS_LINE_CUES = ("roc", "gst", "tel:", "fax:", "invoice", "receipt", "cashier", "qty", "subtotal", "total", "thank you")


@dataclass
class _Candidate:
    field_name: str
    value: str
    confidence: float
    bbox: list[int]
    score: float
    source: str


def _merge_bboxes(bboxes: list[list[int]]) -> list[int]:
    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    ]


def _group_tokens_by_line(tokens: list[OCRToken]) -> list[list[OCRToken]]:
    grouped: dict[int, list[OCRToken]] = {}
    for tok in tokens:
        grouped.setdefault(tok.line_id, []).append(tok)
    return [grouped[lid] for lid in sorted(grouped)]


def _normalize_pan_ocr(candidate: str) -> str | None:
    """Repair common OCR digit/letter confusion inside strict 10-char PAN structure."""
    c = candidate.strip().upper()
    if len(c) != 10:
        return None
    if _PAN_SEARCH_RE.match(c):
        return c
    digit_fix = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
    letter_fix = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"}
    chars = list(c)
    for i in (0, 1, 2, 3, 4, 9):
        if chars[i].isdigit() and chars[i] in letter_fix:
            chars[i] = letter_fix[chars[i]]
    for i in (5, 6, 7, 8):
        if chars[i].isalpha() and chars[i] in digit_fix:
            chars[i] = digit_fix[chars[i]]
    fixed = "".join(chars)
    return fixed if _PAN_SEARCH_RE.match(fixed) else None


def _extract_first_date(text: str) -> str | None:
    for pat in _DATE_PATTERNS:
        m = pat.search(text)
        if m:
            return re.sub(r"\s+", " ", m.group(0)).strip()
    return None


def _extract_best_id_in_text(text: str) -> tuple[str | None, float]:
    """Return (id_string, structural_bonus) if a structured ID/ref appears in text."""
    upper = text.upper()
    m = _PAN_SEARCH_RE.search(upper)
    if m:
        return m.group(0), 0.22
    m = _AADHAAR_SEARCH_RE.search(upper)
    if m:
        return re.sub(r"\s+", " ", m.group(0)).strip(), 0.20
    m = _DL_SEARCH_RE.search(upper)
    if m:
        return m.group(0), 0.18
    m = _VOTER_SEARCH_RE.search(upper)
    if m:
        return m.group(0), 0.17
    m = _PASSPORT_SEARCH_RE.search(upper)
    if m:
        return m.group(0), 0.16
    m = _PAN_OCR_FUZZY_RE.search(upper)
    if m:
        fixed = _normalize_pan_ocr(m.group(0))
        if fixed:
            return fixed, 0.14
    m = _REF_ID_SEARCH_RE.search(upper)
    if m:
        return m.group(0), 0.12
    return None, 0.0


def _split_merged_words(text: str) -> str:
    """Restore spaces in OCR-merged CamelCase or digit-letter runs for prose fields."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    s = re.sub(r"(\d)([A-Za-z])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*-\s*", " - ", s)
    return re.sub(r"\s+", " ", s).strip()


def _match_label(text: str) -> tuple[str | None, str | None, str]:
    """Check if text starts with a known field label (tolerant of merged spaces)."""
    clean = re.sub(r"\s+", " ", text).strip()
    unmerged = re.sub(r"([a-z])([A-Z])", r"\1 \2", clean)
    lower = unmerged.lower()

    for field_name, labels in _FIELD_LABELS.items():
        for lbl in labels:
            pattern = rf"^{re.escape(lbl)}\b\s*[:\-]?\s*(.*)$"
            m = re.match(pattern, lower)
            if m:
                remainder_len = len(m.group(1))
                inline_val = unmerged[len(unmerged) - remainder_len :].strip() if remainder_len > 0 else None
                if inline_val in {":", "-", ""}:
                    inline_val = None
                return field_name, inline_val, lbl
    return None, None, ""


def _is_any_label_line(text: str) -> bool:
    field_name, _, _ = _match_label(text)
    return field_name is not None


def _is_noise_header(text: str) -> bool:
    low = text.lower().strip()
    compact = re.sub(r"\s+", "", low)
    return any(noise in low or noise.replace(" ", "") in compact for noise in _HEADER_NOISE)


def compute_line_features(
    line_text: str,
    bbox: list[int],
    width: int,
    height: int,
    doc_type: DocumentType,
    prev_text: str = "",
) -> np.ndarray:
    """Numeric layout + regex feature vector for ML field candidate scoring."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    xc = ((bbox[0] + bbox[2]) / 2.0) / w
    yc = ((bbox[1] + bbox[3]) / 2.0) / h
    bw = (bbox[2] - bbox[0]) / w
    bh = (bbox[3] - bbox[1]) / h

    n_chars = max(1, len(line_text))
    digit_ratio = sum(c.isdigit() for c in line_text) / n_chars
    alpha_ratio = sum(c.isalpha() for c in line_text) / n_chars
    word_count = min(1.0, len(line_text.split()) / 12.0)

    has_date = 1.0 if _extract_first_date(line_text) else 0.0
    id_val, _ = _extract_best_id_in_text(line_text)
    has_id = 1.0 if id_val else 0.0
    has_pin = 1.0 if _PIN_RE.search(line_text) else 0.0
    has_addr_cue = 1.0 if any(c in line_text.lower() for c in _ADDRESS_CUES) else 0.0
    prev_lbl, _, _ = _match_label(prev_text)
    prev_flags = [1.0 if prev_lbl == f else 0.0 for f in CORE_FIELDS]
    dt_flags = [1.0 if doc_type == dt else 0.0 for dt in ("form", "receipt", "id_card", "letter")]

    return np.array(
        [
            xc,
            yc,
            bw,
            bh,
            digit_ratio,
            alpha_ratio,
            word_count,
            has_date,
            has_id,
            has_pin,
            has_addr_cue,
            *prev_flags,
            *dt_flags,
        ],
        dtype=np.float32,
    )


def extract_fields_baseline(tokens: list[OCRToken]) -> dict[str, ExtractedField]:
    """Naive full-text regex baseline extractor (used for benchmark comparison)."""
    lines = [" ".join(t.text for t in line) for line in _group_tokens_by_line(tokens)]
    joined = "\n".join(lines)
    avg_conf = round(sum(t.confidence for t in tokens) / max(1, len(tokens)), 4) if tokens else 0.0

    results: dict[str, ExtractedField] = {}

    # Naive name regex
    name_m = re.search(r"(?im)^(?:applicant\s+name|customer\s+name|full\s+name|name)\s*[:\-]\s*(.+)$", joined)
    name_val = name_m.group(1).strip() if name_m else None

    # Naive date regex
    date_val = _extract_first_date(joined)

    # Naive ID regex
    id_val, _ = _extract_best_id_in_text(joined)

    # Naive address regex
    addr_m = re.search(r"(?im)^(?:permanent\s+address|address)\s*[:\-]\s*(.+)$", joined)
    addr_val = addr_m.group(1).strip() if addr_m else None

    raw_map = {
        "name": name_val,
        "date": date_val,
        "id_number": id_val,
        "address": addr_val,
    }
    for fname in CORE_FIELDS:
        val = raw_map[fname]
        conf = avg_conf if val else 0.0
        results[fname] = ExtractedField(
            field_name=fname,
            value=val,
            masked_value=mask_field_for_display(fname, val),
            confidence=conf,
            bbox=None,
            source="regex_baseline",
        )
    return results


class HybridFieldExtractor:
    """Layout-aware spatial key-value + rule + trained ML field ranker."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self._bundle: dict[str, Any] | None = None
        if model_path and model_path.exists():
            self._bundle = joblib.load(model_path)

    @property
    def is_trained_model_loaded(self) -> bool:
        return self._bundle is not None

    def _ml_score_line(
        self,
        line_text: str,
        bbox: list[int],
        width: int,
        height: int,
        doc_type: DocumentType,
        prev_text: str,
    ) -> dict[str, float]:
        if self._bundle is None:
            return {}
        tfidf: TfidfVectorizer = self._bundle["tfidf"]
        clf: LogisticRegression = self._bundle["clf"]
        combined_txt = f"{prev_text} || {line_text}"
        x_txt = tfidf.transform([combined_txt]).toarray()
        x_num = compute_line_features(line_text, bbox, width, height, doc_type, prev_text).reshape(1, -1)
        probs = clf.predict_proba(np.hstack([x_txt, x_num]))[0]
        return {cls_name: float(p) for cls_name, p in zip(clf.classes_, probs)}

    def extract(
        self,
        tokens: list[OCRToken],
        doc_type: DocumentType,
        width: int,
        height: int,
    ) -> dict[str, ExtractedField]:
        """Extract name, date, id_number, and address with bboxes and calibrated confidence."""
        if not tokens:
            return {
                fname: ExtractedField(field_name=fname, confidence=0.0, needs_review=True, reason="No OCR tokens")
                for fname in CORE_FIELDS
            }

        lines = _group_tokens_by_line(tokens)
        line_texts = [" ".join(t.text for t in line).strip() for line in lines]
        line_bboxes = [_merge_bboxes([t.bbox for t in line]) for line in lines]
        line_confs = [sum(t.confidence for t in line) / len(line) for line in lines]

        candidates: dict[str, list[_Candidate]] = {f: [] for f in CORE_FIELDS}

        # 1. Spatial key-value extraction (inline, right-of, and below-aligned)
        for idx, line in enumerate(lines):
            full_line = line_texts[idx]
            full_bbox = line_bboxes[idx]
            full_conf = line_confs[idx]

            # Check whole line or left-side token as label
            matched_field, inline_val, matched_lbl = _match_label(full_line)
            if matched_field is None and len(line) >= 2:
                f0, _, lbl0 = _match_label(line[0].text)
                if f0 is not None:
                    matched_field = f0
                    matched_lbl = lbl0
                    inline_val = " ".join(t.text for t in line[1:]).strip()
                    full_bbox = _merge_bboxes([t.bbox for t in line[1:]])
                    full_conf = sum(t.confidence for t in line[1:]) / len(line[1:])

            if matched_field is not None:
                if inline_val and not _is_any_label_line(inline_val):
                    val = inline_val
                    bbox = full_bbox
                    conf = full_conf
                    # If address continues on subsequent aligned lines, merge up to 2 continuation lines
                    if matched_field == "address":
                        val, bbox, conf = self._collect_address_lines(
                            lines, line_texts, line_bboxes, line_confs, idx + 1, seed_val=val, seed_bbox=bbox, seed_conf=conf
                        )
                    bonus = 0.25 if matched_field == "address" else 0.20
                    if matched_field == "date":
                        d_ext = _extract_first_date(val)
                        if d_ext:
                            val = d_ext
                            bonus += 0.12
                        if "dob" in matched_lbl or "birth" in matched_lbl:
                            bonus += 0.10
                    elif matched_field == "id_number":
                        id_ext, id_bonus = _extract_best_id_in_text(val)
                        if id_ext:
                            val = id_ext
                            bonus += id_bonus
                    if matched_field in {"name", "address"}:
                        val = _split_merged_words(val)
                    candidates[matched_field].append(
                        _Candidate(matched_field, val, min(0.99, conf), bbox, 0.80 + bonus, "spatial_kv_inline")
                    )
                elif idx + 1 < len(lines):
                    # Check line immediately below if horizontally aligned
                    next_txt = line_texts[idx + 1]
                    next_bbox = line_bboxes[idx + 1]
                    next_conf = line_confs[idx + 1]
                    if not _is_any_label_line(next_txt) and not _is_noise_header(next_txt):
                        if matched_field == "address":
                            val, bbox, conf = self._collect_address_lines(
                                lines, line_texts, line_bboxes, line_confs, idx + 1
                            )
                        else:
                            val, bbox, conf = next_txt, next_bbox, next_conf
                        if matched_field in {"name", "address"}:
                            val = _split_merged_words(val)
                        candidates[matched_field].append(
                            _Candidate(matched_field, val, min(0.98, conf), bbox, 0.84, "spatial_kv_below")
                        )

        # 2. Pattern & ML ranker scan across all lines (catches unlabelled IDs, DOBs, SROIE receipts, letters)
        for idx, line in enumerate(lines):
            txt = line_texts[idx]
            bbox = line_bboxes[idx]
            conf = line_confs[idx]
            prev_txt = line_texts[idx - 1] if idx > 0 else ""

            ml_probs = self._ml_score_line(txt, bbox, width, height, doc_type, prev_txt)

            # Date patterns
            d_val = _extract_first_date(txt)
            if d_val:
                ml_p = ml_probs.get("date", 0.5)
                score = 0.72 + 0.18 * ml_p
                if "dob" in txt.lower() or "birth" in txt.lower():
                    score += 0.12
                candidates["date"].append(_Candidate("date", d_val, conf, bbox, score, "pattern_ml"))

            # ID patterns
            id_val, id_bonus = _extract_best_id_in_text(txt)
            if id_val:
                ml_p = ml_probs.get("id_number", 0.5)
                score = 0.74 + id_bonus + 0.15 * ml_p
                candidates["id_number"].append(_Candidate("id_number", id_val, conf, bbox, score, "pattern_ml"))

            # Address pattern (PIN/postal code or address cue line, excluding tax/ROC/tel lines)
            low_txt = txt.lower()
            is_non_addr = any(c in low_txt for c in _NON_ADDRESS_LINE_CUES)
            if not _is_any_label_line(txt) and not _is_noise_header(txt) and not is_non_addr:
                has_pin = bool(_PIN_RE.search(txt) or re.search(r"\b\d{5}\b", txt))
                has_cue = any(cue in low_txt for cue in _ADDRESS_CUES)
                if has_pin or (has_cue and len(txt) >= 12):
                    start_idx = idx
                    if idx > 0:
                        prev_l = line_texts[idx - 1]
                        prev_low = prev_l.lower()
                        if (
                            not _is_any_label_line(prev_l)
                            and not _is_noise_header(prev_l)
                            and not any(c in prev_low for c in _NON_ADDRESS_LINE_CUES)
                            and not _extract_first_date(prev_l)
                            and not _extract_best_id_in_text(prev_l)[0]
                            and (len(prev_l.split()) >= 2 or any(c in prev_low for c in _ADDRESS_CUES))
                            and not (doc_type == "receipt" and idx - 1 == 0)
                        ):
                            start_idx = idx - 1
                    val, abbox, aconf = self._collect_address_lines(
                        lines, line_texts, line_bboxes, line_confs, start_idx
                    )
                    val = _split_merged_words(val)
                    ml_p = ml_probs.get("address", 0.5)
                    score = min(0.94, 0.66 + (0.12 if has_pin else 0.05) + (0.05 if has_cue else 0.0) + 0.10 * ml_p)
                    candidates["address"].append(_Candidate("address", val, aconf, abbox, score, "pattern_ml"))

            # Letter / receipt / ID card contextual name extraction
            if not _is_noise_header(txt) and not _is_any_label_line(txt):
                name_cand = self._contextual_name_from_line(txt, idx, line_texts, doc_type, ml_probs)
                if name_cand is not None:
                    cand_txt, cand_score = name_cand
                    cand_txt = _split_merged_words(cand_txt)
                    candidates["name"].append(_Candidate("name", cand_txt, conf, bbox, cand_score, "context_ml"))

        # 3. Select highest-scoring candidate per field and calibrate confidence
        extracted: dict[str, ExtractedField] = {}
        for fname in CORE_FIELDS:
            cands = candidates[fname]
            if not cands:
                extracted[fname] = ExtractedField(
                    field_name=fname,
                    value=None,
                    masked_value=None,
                    confidence=0.0,
                    bbox=None,
                    source="hybrid_ml_spatial",
                    needs_review=True,
                    reason="Field not detected",
                )
                continue

            best = max(cands, key=lambda c: (c.score, c.confidence))
            # Calibrated confidence combines OCR confidence and structural/ML score
            calibrated_conf = round(min(0.99, max(0.05, 0.65 * best.confidence + 0.35 * min(1.0, best.score))), 4)
            extracted[fname] = ExtractedField(
                field_name=fname,
                value=best.value,
                masked_value=mask_field_for_display(fname, best.value),
                confidence=calibrated_conf,
                bbox=best.bbox,
                source=best.source,
            )
        return extracted

    @staticmethod
    def _collect_address_lines(
        lines: list[list[OCRToken]],
        line_texts: list[str],
        line_bboxes: list[list[int]],
        line_confs: list[float],
        start_idx: int,
        seed_val: str | None = None,
        seed_bbox: list[int] | None = None,
        seed_conf: float | None = None,
        max_lines: int = 3,
    ) -> tuple[str, list[int], float]:
        parts: list[str] = [seed_val] if seed_val else []
        bboxes: list[list[int]] = [seed_bbox] if seed_bbox else []
        confs: list[float] = [seed_conf] if seed_conf is not None else []

        taken = 0
        for j in range(start_idx, min(len(lines), start_idx + max_lines)):
            line_toks = lines[j]
            # Filter out unrelated left-column watermark tokens (e.g. "SAMPLE PHOTO" on ID cards)
            clean_toks = [tok for tok in line_toks if not _is_noise_header(tok.text)]
            if seed_bbox is not None and clean_toks:
                aligned = [tok for tok in clean_toks if tok.bbox[2] >= seed_bbox[0] - 50]
                if aligned:
                    clean_toks = aligned
            if not clean_toks:
                continue
            t = " ".join(tok.text for tok in clean_toks).strip()
            cur_b = _merge_bboxes([tok.bbox for tok in clean_toks])
            cur_c = sum(tok.confidence for tok in clean_toks) / len(clean_toks)

            if not t or _is_any_label_line(t) or _is_noise_header(t):
                break
            if any(c in t.lower() for c in _NON_ADDRESS_LINE_CUES):
                break
            if _extract_first_date(t) or _extract_best_id_in_text(t)[0]:
                break
            if any(stop in t.lower() for stop in ("signature", "declaration", "thank you", "sincerely", "total")):
                break
            if bboxes:
                prev_b = bboxes[-1]
                line_h = max(12, prev_b[3] - prev_b[1])
                if cur_b[1] - prev_b[3] > 2.4 * line_h:
                    break
            parts.append(t)
            bboxes.append(cur_b)
            confs.append(cur_c)
            taken += 1
            if _PIN_RE.search(t):
                break
            if taken >= max_lines:
                break

        val = ", ".join(p.strip(" ,") for p in parts if p.strip(" ,"))
        merged_bbox = _merge_bboxes(bboxes) if bboxes else [0, 0, 1, 1]
        avg_conf = sum(confs) / max(1, len(confs))
        return val, merged_bbox, avg_conf

    @staticmethod
    def _contextual_name_from_line(
        txt: str,
        idx: int,
        line_texts: list[str],
        doc_type: DocumentType,
        ml_probs: dict[str, float],
    ) -> tuple[str, float] | None:
        # Letter patterns: "Dear Mr. Aarav Sharma," or "This is to certify that Aarav Sharma"
        m = re.search(
            r"(?:certify\s+that|dear)\s+(?:mr\.?|ms\.?|mrs\.?|dr\.?)?\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,3})",
            txt,
            re.IGNORECASE,
        )
        if m:
            return m.group(1).strip(" ,."), 0.88

        ml_p = ml_probs.get("name", 0.0)
        # Receipt merchant headers at top (e.g. "OJC MARKETING SDN BHD")
        if doc_type == "receipt" and idx <= 2 and not any(c in txt.lower() for c in _ADDRESS_CUES):
            if any(corp in txt.upper() for corp in ("SDN", "BHD", "LTD", "ENTERPRISE", "SERVICES", "CENTER", "MART", "RESTAURANT", "GALLERY", "PETRON", "SB")):
                return txt.strip(), 0.82

        # Clean 2-4 word alphabetic name candidate
        cleaned = re.sub(r"[^A-Za-z.\s]", "", txt).strip()
        words = [w for w in cleaned.split() if len(w) >= 2]
        if not (2 <= len(words) <= 4) or any(c.isdigit() for c in txt):
            return None
        if any(cue in txt.lower() for cue in _ADDRESS_CUES):
            return None

        if doc_type == "receipt" and idx <= 2:
            return txt.strip(), 0.72 + 0.2 * ml_p
        if doc_type == "id_card" and 1 <= idx <= 4:
            return txt.strip(), 0.74 + 0.2 * ml_p
        if ml_p >= 0.55:
            return txt.strip(), 0.65 + 0.25 * ml_p
        return None


def train_field_ranker(
    samples: list[tuple[str, list[int], int, int, DocumentType, str, str]],
    output_path: Path,
) -> dict[str, Any]:
    """Train and persist lightweight CPU ML field candidate ranker (<5 MB)."""
    texts = [f"{prev_txt} || {txt}" for txt, _, _, _, _, prev_txt, _ in samples]
    feats = np.vstack(
        [
            compute_line_features(txt, bbox, w, h, dt, prev_txt)
            for txt, bbox, w, h, dt, prev_txt, _ in samples
        ]
    )
    labels = [lbl for _, _, _, _, _, _, lbl in samples]

    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1000, lowercase=True)
    x_txt = tfidf.fit_transform(texts).toarray()
    x = np.hstack([x_txt, feats])

    clf = LogisticRegression(max_iter=1000, C=2.0)
    clf.fit(x, labels)

    bundle = {"tfidf": tfidf, "clf": clf, "classes": list(clf.classes_)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return bundle
