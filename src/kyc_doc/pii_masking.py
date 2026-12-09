"""PII masking utilities and safe logging filter for BFSI compliance."""

from __future__ import annotations

import logging
import re
from pathlib import Path

_PAN_RE = re.compile(r"\b([A-Z]{5})(\d{4})([A-Z])\b")
_AADHAAR_RE = re.compile(r"\b(\d{4})([\s-]?)(\d{4})([\s-]?)(\d{4})\b")
_PASSPORT_RE = re.compile(r"\b([A-Z])(\d{5})(\d{2})\b")
_VOTER_RE = re.compile(r"\b([A-Z]{3})(\d{4})(\d{3})\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?([6-9]\d{5})(\d{4})(?!\d)")
_LONG_DIGIT_RE = re.compile(r"(?<!\d)(\d{3,})(\d{4})(?!\d)")


def mask_sensitive_number(value: str | None, keep_last: int = 4) -> str | None:
    """Mask an ID or sensitive numeric string while retaining only trailing characters."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return cleaned

    alnum_chars = [ch for ch in cleaned if ch.isalnum()]
    if len(alnum_chars) <= keep_last:
        return "*" * len(cleaned)

    keep_indices: set[int] = set()
    kept = 0
    for idx in range(len(cleaned) - 1, -1, -1):
        if cleaned[idx].isalnum():
            keep_indices.add(idx)
            kept += 1
            if kept >= keep_last:
                break

    masked_chars = []
    for idx, ch in enumerate(cleaned):
        if idx in keep_indices or not ch.isalnum():
            masked_chars.append(ch)
        else:
            masked_chars.append("X")
    return "".join(masked_chars)


def mask_text_pii(text: str | None) -> str:
    """Scrub PAN, Aadhaar, Passport, Voter ID, phone, and long numbers from free text."""
    if not text:
        return ""
    masked = _AADHAAR_RE.sub(lambda m: f"XXXX{m.group(2)}XXXX{m.group(4)}{m.group(5)}", text)
    masked = _PAN_RE.sub(lambda m: f"XXXXX**{m.group(2)[-2:]}{m.group(3)}", masked)
    masked = _PASSPORT_RE.sub(lambda m: f"{m.group(1)}XXXXX{m.group(3)}", masked)
    masked = _VOTER_RE.sub(lambda m: f"XXX****{m.group(3)}", masked)
    masked = _PHONE_RE.sub(lambda m: f"XXXXXX{m.group(2)}", masked)
    masked = _LONG_DIGIT_RE.sub(lambda m: ("X" * len(m.group(1))) + m.group(2), masked)
    return masked


def mask_field_for_display(field_name: str, value: str | None) -> str | None:
    """Apply field-appropriate masking for UI display and audit storage."""
    if value is None:
        return None
    if field_name == "id_number":
        return mask_sensitive_number(value, keep_last=4)
    return mask_text_pii(value)


class PIIMaskingLogFilter(logging.Filter):
    """Logging filter that guarantees sensitive numbers are masked before hitting logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = mask_text_pii(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    mask_text_pii(arg) if isinstance(arg, str) else arg for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (mask_text_pii(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        return True


def configure_masked_logger(name: str = "kyc_doc", log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create or return a logger configured with PII masking on every handler."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        pii_filter = PIIMaskingLogFilter()

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(pii_filter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            file_handler.addFilter(pii_filter)
            logger.addHandler(file_handler)

    return logger
