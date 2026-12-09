"""CPU-first OCR engine wrapper using RapidOCR (ONNXRuntime) + optional Telugu Tesseract fallback."""

from __future__ import annotations

import re
import shutil
import statistics
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from .schemas import OCRToken

_TELUGU_CHAR_RE = re.compile(r"[\u0C00-\u0C7F]")


def contains_telugu(text: str) -> bool:
    """Return True if text contains Telugu Unicode characters."""
    return bool(_TELUGU_CHAR_RE.search(text or ""))


def _classify_script(text: str) -> str:
    has_te = contains_telugu(text)
    has_ascii = any("A" <= c <= "Z" or "a" <= c <= "z" or "0" <= c <= "9" for c in text)
    if has_te and has_ascii:
        return "mixed"
    if has_te:
        return "telugu"
    return "latin"


@lru_cache(maxsize=1)
def _get_rapidocr_instance() -> Any:
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def tesseract_telugu_available() -> bool:
    """Check whether system tesseract binary and Telugu traineddata ('tel') are installed."""
    if not shutil.which("tesseract"):
        return False
    try:
        import pytesseract

        langs = pytesseract.get_languages(config="")
        return "tel" in langs
    except Exception:
        return False


def _polygon_to_bbox(poly: list[list[float]] | list[float]) -> list[int]:
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    return [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]


def assign_reading_order_lines(tokens: list[OCRToken]) -> list[OCRToken]:
    """Group OCR boxes into reading-order lines (top-to-bottom, left-to-right)."""
    if not tokens:
        return []

    heights = [max(1, t.bbox[3] - t.bbox[1]) for t in tokens]
    median_h = statistics.median(heights)
    y_tol = max(8.0, 0.55 * median_h)

    sorted_by_y = sorted(tokens, key=lambda t: ((t.bbox[1] + t.bbox[3]) / 2.0, t.bbox[0]))
    lines: list[list[OCRToken]] = []
    line_y_centers: list[float] = []

    for tok in sorted_by_y:
        yc = (tok.bbox[1] + tok.bbox[3]) / 2.0
        if not lines or abs(yc - line_y_centers[-1]) > y_tol:
            lines.append([tok])
            line_y_centers.append(yc)
        else:
            lines[-1].append(tok)
            line_y_centers[-1] = sum((t.bbox[1] + t.bbox[3]) / 2.0 for t in lines[-1]) / len(lines[-1])

    ordered: list[OCRToken] = []
    for line_idx, line_tokens in enumerate(lines):
        line_tokens.sort(key=lambda t: t.bbox[0])
        for tok in line_tokens:
            ordered.append(
                OCRToken(
                    text=tok.text,
                    confidence=tok.confidence,
                    bbox=tok.bbox,
                    line_id=line_idx,
                    script=tok.script,
                )
            )
    return ordered


def _run_rapidocr(img_bgr: np.ndarray) -> list[OCRToken]:
    engine = _get_rapidocr_instance()
    raw_result, _ = engine(img_bgr)
    if not raw_result:
        return []

    tokens: list[OCRToken] = []
    for item in raw_result:
        if len(item) < 3:
            continue
        poly, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        conf = max(0.0, min(1.0, conf))
        bbox = _polygon_to_bbox(poly)
        tokens.append(
            OCRToken(
                text=text,
                confidence=round(conf, 4),
                bbox=bbox,
                script=_classify_script(text),
            )
        )
    return tokens


def _run_tesseract(img_bgr: np.ndarray, lang: str = "eng", config: str = "") -> list[OCRToken]:
    import pytesseract
    from pytesseract import Output

    rgb = img_bgr[:, :, ::-1]
    data = pytesseract.image_to_data(rgb, lang=lang, config=config, output_type=Output.DICT)
    n = len(data["text"])

    line_groups: dict[tuple[int, int, int], list[tuple[str, float, list[int]]]] = {}
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue
        raw_conf = float(data["conf"][i])
        if raw_conf < 0:
            continue
        x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        line_groups.setdefault(key, []).append((txt, max(0.0, min(1.0, raw_conf / 100.0)), [x, y, x + w, y + h]))

    tokens: list[OCRToken] = []
    for items in line_groups.values():
        text = " ".join(it[0] for it in items).strip()
        avg_conf = sum(it[1] for it in items) / len(items)
        x1 = min(it[2][0] for it in items)
        y1 = min(it[2][1] for it in items)
        x2 = max(it[2][2] for it in items)
        y2 = max(it[2][3] for it in items)
        tokens.append(
            OCRToken(
                text=text,
                confidence=round(avg_conf, 4),
                bbox=[x1, y1, x2, y2],
                script=_classify_script(text),
            )
        )
    return tokens


def _find_uncovered_text_regions(img_bgr: np.ndarray, tokens: list[OCRToken], max_regions: int = 4) -> list[list[int]]:
    """Find text-line bands not covered by RapidOCR (e.g. non-Latin Telugu script lines)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    uncovered = ink.copy()
    for tok in tokens:
        x1, y1, x2, y2 = tok.bbox
        cv2.rectangle(uncovered, (max(0, x1 - 6), max(0, y1 - 4)), (min(w, x2 + 6), min(h, y2 + 4)), 0, -1)

    # Strip long form table borders / horizontal & vertical rules before grouping text lines
    h_lines = cv2.morphologyEx(uncovered, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (65, 1)))
    v_lines = cv2.morphologyEx(uncovered, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 55)))
    uncovered = cv2.subtract(uncovered, cv2.bitwise_or(h_lines, v_lines))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (22, 3))
    dilated = cv2.dilate(uncovered, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[list[int]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 60 or bh < 12 or bh > 65 or (bw / max(1, bh)) < 1.5:
            continue
        roi = uncovered[by : by + bh, bx : bx + bw]
        fill_ratio = float(np.count_nonzero(roi)) / float(bw * bh)
        if 0.06 <= fill_ratio <= 0.55:
            boxes.append([bx, by, bx + bw, by + bh])

    if not boxes:
        return []

    boxes.sort(key=lambda b: (b[1], b[0]))
    merged: list[list[int]] = []
    for b in boxes:
        if merged and b[1] - merged[-1][3] <= 36 and min(b[2], merged[-1][2]) - max(b[0], merged[-1][0]) > -80:
            merged[-1] = [
                min(merged[-1][0], b[0]),
                min(merged[-1][1], b[1]),
                max(merged[-1][2], b[2]),
                max(merged[-1][3], b[3]),
            ]
        else:
            merged.append(b)

    padded: list[list[int]] = []
    for x1, y1, x2, y2 in merged[:max_regions]:
        padded.append([max(0, x1 - 14), max(0, y1 - 12), min(w, x2 + 14), min(h, y2 + 12)])
    return padded


def run_ocr(
    img_bgr: np.ndarray,
    engine: str = "auto",
    enable_telugu: bool = True,
) -> tuple[list[OCRToken], str]:
    """Run CPU OCR and return reading-order tokens plus engine identifier."""
    engine = engine.lower().strip()
    has_tel = enable_telugu and tesseract_telugu_available()

    if engine == "tesseract":
        if not shutil.which("tesseract"):
            raise RuntimeError("Tesseract binary not found on PATH.")
        lang = "tel+eng" if has_tel else "eng"
        tokens = _run_tesseract(img_bgr, lang=lang)
        return assign_reading_order_lines(tokens), f"tesseract:{lang}"

    # Default / auto: RapidOCR ONNXRuntime (~0.4-1.0s CPU)
    tokens = _run_rapidocr(img_bgr)
    engine_used = "rapidocr"

    # Targeted Telugu + uncovered text fallback using cropped regions (<200ms CPU)
    if has_tel:
        found_tel = False
        regions = _find_uncovered_text_regions(img_bgr, tokens)
        for rx1, ry1, rx2, ry2 in regions:
            crop = img_bgr[ry1:ry2, rx1:rx2]
            crop_tokens = _run_tesseract(crop, lang="tel+eng", config="--psm 6")
            for ct in crop_tokens:
                shifted = OCRToken(
                    text=ct.text,
                    confidence=ct.confidence,
                    bbox=[ct.bbox[0] + rx1, ct.bbox[1] + ry1, ct.bbox[2] + rx1, ct.bbox[3] + ry1],
                    script=ct.script,
                )
                if contains_telugu(shifted.text):
                    tokens.append(shifted)
                    found_tel = True
                elif shifted.confidence >= 0.65 and re.search(r"\d{2}[/-]\d{2}[/-]\d{4}", shifted.text):
                    tokens.append(shifted)

        if not found_tel and ([t for t in tokens if t.confidence < 0.72] or not tokens):
            tel_tokens = _run_tesseract(img_bgr, lang="tel+eng")
            tel_only = [t for t in tel_tokens if contains_telugu(t.text)]
            if tel_only:
                tokens.extend(tel_only)
                found_tel = True

        if found_tel:
            engine_used = "rapidocr+tesseract_tel"

    return assign_reading_order_lines(tokens), engine_used


def extract_telugu_fields(tokens: list[OCRToken]) -> list[dict[str, object]]:
    """Collect any detected Telugu script tokens along with inferred field hints."""
    label_hints = {
        "పేరు": "name",
        "నామము": "name",
        "తేదీ": "date",
        "జన్మదినం": "date",
        "చిరునామా": "address",
        "రునామా": "address",
        "నివాసం": "address",
        "గుర్తింపు": "id_number",
        "సంఖ్య": "id_number",
    }
    results: list[dict[str, object]] = []
    for tok in tokens:
        if not contains_telugu(tok.text):
            continue
        inferred = "telugu_text"
        for kw, mapped in label_hints.items():
            if kw in tok.text:
                inferred = f"telugu_{mapped}"
                break
        results.append(
            {
                "field_hint": inferred,
                "text": tok.text,
                "confidence": tok.confidence,
                "bbox": tok.bbox,
            }
        )
    return results
