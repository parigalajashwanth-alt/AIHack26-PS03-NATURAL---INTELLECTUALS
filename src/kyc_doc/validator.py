"""Validation rules engine for dates, ID formats (with Verhoeff checksum), mandatory fields, and cross-field checks."""

from __future__ import annotations

import re
from datetime import date, datetime

from .schemas import CORE_FIELDS, DocumentType, ExtractedField, ValidationIssue

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_RE = re.compile(r"^[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]$")
_PAN_LOOSE_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
_AADHAAR_RE = re.compile(r"^\d{12}$")
_PASSPORT_RE = re.compile(r"^[A-Z]\d{7}$")
_VOTER_RE = re.compile(r"^[A-Z]{3}\d{7}$")
_DL_RE = re.compile(r"^[A-Z]{2}\d{2}[\s-]?(?:19|20)\d{2}\d{6,7}$")
_REF_ID_RE = re.compile(r"^[A-Z0-9][A-Z0-9/\-_]{3,28}$")

_DATE_FORMATS = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%m/%d/%Y",
)


def compute_verhoeff_check_digit(number_prefix: str) -> str:
    """Compute the Verhoeff check digit for an Aadhaar 11-digit prefix."""
    c = 0
    for i, ch in enumerate(reversed(number_prefix)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def verify_verhoeff_checksum(number: str) -> bool:
    """Verify Verhoeff check digit for a 12-digit Aadhaar number."""
    if not number.isdigit() or len(number) < 2:
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def parse_date_string(raw: str | None) -> date | None:
    """Parse common KYC date formats cleanly into a datetime.date."""
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().replace(",", ""))
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def classify_id_format(raw_id: str | None) -> tuple[str, bool, str]:
    """Identify ID format and validate structural/checksum rules."""
    if not raw_id or not raw_id.strip():
        return "MISSING", False, "ID number is missing."

    compact = re.sub(r"[\s]+", "", raw_id.strip().upper())
    digits_only = re.sub(r"[\s\-]+", "", raw_id.strip())

    if _PAN_RE.match(compact):
        return "PAN", True, "Valid PAN format."
    if _PAN_LOOSE_RE.match(compact):
        return "PAN", False, "PAN 4th character holder-type code is invalid."

    if _AADHAAR_RE.match(digits_only):
        if digits_only[0] in {"0", "1"}:
            return "AADHAAR", False, "Aadhaar cannot begin with 0 or 1."
        if not verify_verhoeff_checksum(digits_only):
            return "AADHAAR", False, "Aadhaar failed Verhoeff checksum validation."
        return "AADHAAR", True, "Valid Aadhaar (Verhoeff checksum passed)."

    if _PASSPORT_RE.match(compact):
        return "PASSPORT", True, "Valid Passport format."
    if _VOTER_RE.match(compact):
        return "VOTER_ID", True, "Valid Voter ID format."
    if _DL_RE.match(raw_id.strip().upper()):
        return "DRIVING_LICENCE", True, "Valid Driving Licence format."

    if _REF_ID_RE.match(compact) and sum(c.isdigit() for c in compact) >= 2:
        return "REFERENCE_ID", True, "Valid alphanumeric receipt/form reference ID."

    return "UNKNOWN", False, f"Unrecognized or malformed ID format: '{raw_id[:4]}***'."


def validate_document_fields(
    doc_type: DocumentType,
    fields: dict[str, ExtractedField],
    confidence_threshold: float = 0.80,
    is_blurry: bool = False,
) -> tuple[bool, list[ValidationIssue], list[str]]:
    """Run mandatory, format, cross-field, and confidence gate checks."""
    issues: list[ValidationIssue] = []
    review_reasons: list[str] = []

    # 1. Mandatory fields check
    for fname in CORE_FIELDS:
        field = fields.get(fname)
        if field is None or not (field.value or "").strip():
            issues.append(
                ValidationIssue(
                    rule_id="VAL_MANDATORY_MISSING",
                    severity="error",
                    field_name=fname,
                    message=f"Mandatory field '{fname}' is missing or empty.",
                )
            )
            if field is not None:
                field.needs_review = True
                field.reason = "Missing mandatory field"

    # 2. Date format & bounds check
    date_field = fields.get("date")
    parsed_date: date | None = None
    if date_field and (date_field.value or "").strip():
        parsed_date = parse_date_string(date_field.value)
        if parsed_date is None:
            issues.append(
                ValidationIssue(
                    rule_id="VAL_DATE_FORMAT",
                    severity="error",
                    field_name="date",
                    message="Date does not match valid DD/MM/YYYY, YYYY-MM-DD, or DD-MMM-YYYY formats.",
                )
            )
            date_field.needs_review = True
            date_field.reason = "Invalid date format"
        else:
            today = date.today()
            if parsed_date.year < 1900 or parsed_date > date(today.year + 1, 12, 31):
                issues.append(
                    ValidationIssue(
                        rule_id="VAL_DATE_RANGE",
                        severity="error",
                        field_name="date",
                        message=f"Parsed date {parsed_date.isoformat()} falls outside valid KYC bounds.",
                    )
                )
                date_field.needs_review = True
                date_field.reason = "Date out of plausible range"

    # 3. ID format + document type compatibility check
    id_field = fields.get("id_number")
    if id_field and (id_field.value or "").strip():
        id_kind, id_ok, id_msg = classify_id_format(id_field.value)
        if not id_ok:
            issues.append(
                ValidationIssue(
                    rule_id="VAL_ID_FORMAT",
                    severity="error",
                    field_name="id_number",
                    message=id_msg,
                )
            )
            id_field.needs_review = True
            id_field.reason = id_msg
        elif doc_type == "id_card" and id_kind == "REFERENCE_ID":
            issues.append(
                ValidationIssue(
                    rule_id="VAL_CROSS_DOC_ID_TYPE",
                    severity="error",
                    field_name="id_number",
                    message="ID-style card requires government ID format (PAN, Aadhaar, Passport, Voter ID, or DL).",
                )
            )
            id_field.needs_review = True
            id_field.reason = "Non-government ID format on ID card"

    # 4. Cross-field checks
    name_field = fields.get("name")
    addr_field = fields.get("address")

    if name_field and (name_field.value or "").strip():
        name_val = name_field.value.strip()
        alpha_count = sum(c.isalpha() for c in name_val)
        if alpha_count < 3 or name_val.isdigit():
            issues.append(
                ValidationIssue(
                    rule_id="VAL_NAME_FORMAT",
                    severity="error",
                    field_name="name",
                    message="Extracted name contains too few alphabetic characters.",
                )
            )
            name_field.needs_review = True
            name_field.reason = "Suspicious name format"
        if id_field and id_field.value and name_val.upper() == id_field.value.strip().upper():
            issues.append(
                ValidationIssue(
                    rule_id="VAL_CROSS_NAME_EQ_ID",
                    severity="error",
                    field_name="name",
                    message="Cross-field check failed: Name cannot equal ID number.",
                )
            )
            name_field.needs_review = True
            name_field.reason = "Name duplicates ID number"

    if addr_field and (addr_field.value or "").strip():
        addr_val = addr_field.value.strip()
        if len(addr_val) < 8:
            issues.append(
                ValidationIssue(
                    rule_id="VAL_ADDRESS_TOO_SHORT",
                    severity="error",
                    field_name="address",
                    message="Extracted address is too short to be a valid KYC address.",
                )
            )
            addr_field.needs_review = True
            addr_field.reason = "Address incomplete"
        if name_field and name_field.value and addr_val.lower() == name_field.value.strip().lower():
            issues.append(
                ValidationIssue(
                    rule_id="VAL_CROSS_NAME_EQ_ADDR",
                    severity="error",
                    field_name="address",
                    message="Cross-field check failed: Address cannot duplicate Name.",
                )
            )
            addr_field.needs_review = True
            addr_field.reason = "Address duplicates Name"

    # 5. Confidence & scan blur gate
    effective_threshold = confidence_threshold + (0.06 if is_blurry else 0.0)
    for fname, field in fields.items():
        if field.confidence < effective_threshold:
            field.needs_review = True
            if not field.reason:
                field.reason = f"Low confidence ({field.confidence:.2f} < {effective_threshold:.2f})"
            review_reasons.append(f"{fname}: {field.reason}")
        elif field.needs_review and field.reason:
            review_reasons.append(f"{fname}: {field.reason}")

    if is_blurry:
        issues.append(
            ValidationIssue(
                rule_id="VAL_QUALITY_BLUR",
                severity="warning",
                field_name=None,
                message="Input scan had low edge sharpness (blur); sharpened before OCR.",
            )
        )

    errors = [iss for iss in issues if iss.severity == "error"]
    validation_passed = len(errors) == 0
    if not validation_passed:
        for err in errors:
            msg = f"{err.rule_id}: {err.message}"
            if msg not in review_reasons:
                review_reasons.append(msg)

    return validation_passed, issues, review_reasons
