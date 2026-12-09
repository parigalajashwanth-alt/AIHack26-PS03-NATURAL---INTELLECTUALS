"""Generate realistic synthetic KYC documents (forms, receipts, ID cards, letters) + ground truth.

All ID numbers, names, dates, and addresses are 100% synthetic (no real PII/IDs).
Includes stretch cases: skewed scans, blurred scans, validation failure cases, and Telugu text.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kyc_doc.validator import compute_verhoeff_check_digit  # noqa: E402

FIRST_NAMES = [
    "Aarav",
    "Ananya",
    "Karthik",
    "Divya",
    "Rohan",
    "Sneha",
    "Vikram",
    "Meera",
    "Pranav",
    "Lakshmi",
    "Siddharth",
    "Neha",
    "Arjun",
    "Pooja",
    "Harsha",
    "Kavya",
]
LAST_NAMES = [
    "Sharma",
    "Reddy",
    "Nair",
    "Patel",
    "Verma",
    "Rao",
    "Kulkarni",
    "Iyer",
    "Gupta",
    "Menon",
    "Deshmukh",
    "Choudhary",
]
STREETS = [
    "14 MG Road, Indiranagar",
    "42 Banjara Hills Road No 3",
    "88 Jubilee Hills Phase 2",
    "19 Anna Salai, Teynampet",
    "702 Silver Oak Apt, Madhapur",
    "25 FC Road, Shivajinagar",
    "118 Sector 14, Gurugram",
    "56 Park Street, Ballygunge",
]
CITIES = [
    ("Hyderabad", "Telangana", "500034"),
    ("Bengaluru", "Karnataka", "560038"),
    ("Chennai", "Tamil Nadu", "600018"),
    ("Pune", "Maharashtra", "411004"),
    ("Mumbai", "Maharashtra", "400051"),
    ("Kolkata", "West Bengal", "700019"),
]
MERCHANTS = [
    "Bharati Utility Services",
    "Metro FinServe Center",
    "Deccan Telecom & Broadband",
    "City Municipal Tax Counter",
]
TELUGU_SAMPLES = [
    ("పేరు: కార్తీక్ రెడ్డి", "చిరునామా: బంజారా హిల్స్, హైదరాబాద్"),
    ("పేరు: అనన్య శర్మ", "చిరునామా: మాధాపూర్, హైదరాబాద్"),
    ("పేరు: ప్రణవ్ రావు", "చిరునామా: ఇందిరానగర్, బెంగళూరు"),
]


def _load_font(size: int, bold: bool = False, telugu: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if telugu:
        candidates = [
            "/System/Library/Fonts/KohinoorTelugu.ttc",
            "/System/Library/Fonts/Supplemental/Telugu MN.ttc",
            "/System/Library/Fonts/Supplemental/Telugu Sangam MN.ttc",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_pan(rng: random.Random, last_name: str) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    p1 = "".join(rng.choice(letters) for _ in range(3))
    p4 = "P"  # Individual holder
    p5 = last_name[0].upper()
    digits = "".join(str(rng.randint(0, 9)) for _ in range(4))
    p10 = rng.choice(letters)
    return f"{p1}{p4}{p5}{digits}{p10}"


def _make_aadhaar(rng: random.Random) -> str:
    first = str(rng.randint(2, 9))
    rest10 = "".join(str(rng.randint(0, 9)) for _ in range(10))
    prefix11 = first + rest10
    chk = compute_verhoeff_check_digit(prefix11)
    full = prefix11 + chk
    return f"{full[0:4]} {full[4:8]} {full[8:12]}"


def _make_dob(rng: random.Random) -> str:
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    year = rng.randint(1975, 2003)
    return f"{day:02d}/{month:02d}/{year}"


def _make_recent_date(rng: random.Random) -> str:
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    year = rng.choice([2025, 2026])
    return f"{day:02d}/{month:02d}/{year}"


def _render_id_card(rec: dict[str, str], telugu_pair: tuple[str, str] | None = None) -> Image.Image:
    w, h = 1050, 640
    img = Image.new("RGB", (w, h), (242, 246, 252))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(18, bold=True)
    f_lbl = _load_font(20, bold=True)
    f_val = _load_font(22, bold=False)
    f_small = _load_font(15, bold=False)

    # Header banner
    draw.rectangle([(0, 0), (w, 95)], fill=(20, 58, 118))
    draw.text((35, 20), "SYNTHETIC KYC IDENTITY CARD (SAMPLE)", fill=(255, 255, 255), font=f_title)
    draw.text((35, 58), "SIMULATED TRAINING & TEST DOCUMENT - NOT A REAL ID", fill=(210, 228, 255), font=f_small)

    # Photo placeholder box
    draw.rectangle([(45, 135), (255, 395)], fill=(215, 224, 238), outline=(90, 115, 150), width=3)
    draw.ellipse([(110, 175), (190, 255)], fill=(150, 170, 200))
    draw.rectangle([(90, 270), (210, 365)], fill=(150, 170, 200))
    draw.text((88, 370), "SAMPLE PHOTO", fill=(70, 85, 110), font=f_small)

    # Fields
    x0 = 300
    draw.text((x0, 140), "Name:", fill=(55, 70, 95), font=f_lbl)
    draw.text((x0 + 175, 140), rec["name"], fill=(15, 20, 30), font=f_val)

    draw.text((x0, 200), "DOB:", fill=(55, 70, 95), font=f_lbl)
    draw.text((x0 + 175, 200), rec["date"], fill=(15, 20, 30), font=f_val)

    draw.text((x0, 260), "ID Number:", fill=(55, 70, 95), font=f_lbl)
    draw.text((x0 + 175, 260), rec["id_number"], fill=(10, 40, 100), font=f_title)

    draw.text((x0, 330), "Address:", fill=(55, 70, 95), font=f_lbl)
    addr_lines = rec["address_lines"].split("\n")
    for i, aline in enumerate(addr_lines):
        draw.text((x0 + 175, 330 + i * 32), aline, fill=(20, 25, 35), font=f_val)

    if telugu_pair:
        f_te = _load_font(22, telugu=True)
        draw.text((45, 450), telugu_pair[0], fill=(25, 45, 85), font=f_te)
        draw.text((45, 495), telugu_pair[1], fill=(25, 45, 85), font=f_te)

    draw.line([(40, 565), (w - 40, 565)], fill=(170, 185, 205), width=2)
    draw.text((45, 582), "SYNTHETIC E-KYC VERIFICATION CARD | BANKING DEMO ONLY", fill=(95, 105, 120), font=f_sub)
    return img


def _render_form(rec: dict[str, str], telugu_pair: tuple[str, str] | None = None) -> Image.Image:
    w, h = 1100, 1400
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(30, bold=True)
    f_sec = _load_font(22, bold=True)
    f_lbl = _load_font(21, bold=True)
    f_val = _load_font(21, bold=False)

    draw.rectangle([(50, 45), (w - 50, 145)], fill=(235, 241, 250), outline=(40, 70, 120), width=2)
    draw.text((75, 65), "CUSTOMER KYC APPLICATION FORM", fill=(20, 45, 95), font=f_title)
    draw.text((75, 108), "Section A: Applicant Identity & Address Details (Synthetic Sample)", fill=(65, 80, 105), font=f_sec)

    rows = [
        ("Applicant Name:", rec["name"]),
        ("Date of Birth:", rec["date"]),
        ("ID Number:", rec["id_number"]),
        ("Account Type:", "Savings KYC Verification"),
    ]
    y = 200
    for lbl, val in rows:
        draw.rectangle([(60, y), (370, y + 65)], outline=(120, 130, 145), width=2, fill=(248, 250, 253))
        draw.rectangle([(370, y), (w - 60, y + 65)], outline=(120, 130, 145), width=2)
        draw.text((80, y + 18), lbl, fill=(35, 45, 65), font=f_lbl)
        draw.text((395, y + 18), val, fill=(10, 15, 25), font=f_val)
        y += 85

    # Address box (multi-line)
    draw.rectangle([(60, y), (370, y + 145)], outline=(120, 130, 145), width=2, fill=(248, 250, 253))
    draw.rectangle([(370, y), (w - 60, y + 145)], outline=(120, 130, 145), width=2)
    draw.text((80, y + 25), "Permanent Address:", fill=(35, 45, 65), font=f_lbl)
    for i, aline in enumerate(rec["address_lines"].split("\n")):
        draw.text((395, y + 22 + i * 36), aline, fill=(10, 15, 25), font=f_val)
    y += 195

    if telugu_pair:
        f_te = _load_font(22, telugu=True)
        draw.rectangle([(60, y), (w - 60, y + 120)], outline=(120, 130, 145), width=2, fill=(252, 252, 245))
        draw.text((80, y + 18), telugu_pair[0], fill=(20, 40, 80), font=f_te)
        draw.text((80, y + 64), telugu_pair[1], fill=(20, 40, 80), font=f_te)
        y += 160

    draw.text((65, y + 30), "Declaration: I hereby declare that the synthetic KYC details above are accurate.", fill=(50, 55, 65), font=f_val)
    draw.line([(65, y + 170), (360, y + 170)], fill=(40, 40, 40), width=2)
    draw.text((65, y + 185), "Applicant Signature", fill=(70, 75, 85), font=f_lbl)
    return img


def _render_receipt(rec: dict[str, str], merchant: str) -> Image.Image:
    w, h = 920, 1220
    img = Image.new("RGB", (w, h), (252, 252, 250))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28, bold=True)
    f_lbl = _load_font(21, bold=True)
    f_val = _load_font(21, bold=False)

    draw.text((70, 55), merchant.upper(), fill=(15, 30, 60), font=f_title)
    draw.text((70, 100), "OFFICIAL PAYMENT RECEIPT / TAX INVOICE", fill=(70, 80, 95), font=f_lbl)
    draw.line([(60, 145), (w - 60, 145)], fill=(40, 40, 40), width=2)

    draw.text((70, 175), f"Receipt No: {rec['id_number']}", fill=(15, 20, 30), font=f_lbl)
    draw.text((70, 220), f"Date: {rec['date']}", fill=(15, 20, 30), font=f_val)
    draw.text((70, 275), f"Customer Name: {rec['name']}", fill=(15, 20, 30), font=f_val)

    draw.text((70, 330), "Address:", fill=(15, 20, 30), font=f_lbl)
    for i, aline in enumerate(rec["address_lines"].split("\n")):
        draw.text((195, 330 + i * 34), aline, fill=(15, 20, 30), font=f_val)

    draw.line([(60, 445), (w - 60, 445)], fill=(120, 120, 120), width=2)
    draw.text((70, 470), "Description", fill=(20, 20, 20), font=f_lbl)
    draw.text((650, 470), "Amount (INR)", fill=(20, 20, 20), font=f_lbl)
    draw.line([(60, 510), (w - 60, 510)], fill=(120, 120, 120), width=1)
    draw.text((70, 535), "KYC Processing & Verification Fee", fill=(35, 35, 35), font=f_val)
    draw.text((690, 535), "500.00", fill=(35, 35, 35), font=f_val)
    draw.text((70, 585), "GST (18%)", fill=(35, 35, 35), font=f_val)
    draw.text((690, 585), "90.00", fill=(35, 35, 35), font=f_val)
    draw.line([(60, 640), (w - 60, 640)], fill=(40, 40, 40), width=2)
    draw.text((70, 665), "TOTAL PAID", fill=(10, 10, 10), font=f_title)
    draw.text((665, 665), "INR 590.00", fill=(10, 10, 10), font=f_title)
    draw.text((70, 770), "Thank you for your payment. System generated receipt.", fill=(90, 95, 105), font=f_val)
    return img


def _render_letter(rec: dict[str, str]) -> Image.Image:
    w, h = 1100, 1380
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28, bold=True)
    f_lbl = _load_font(21, bold=True)
    f_val = _load_font(21, bold=False)

    draw.text((75, 65), "NATIONAL TRUST BANK - KYC VERIFICATION LETTER", fill=(20, 45, 95), font=f_title)
    draw.line([(75, 115), (w - 75, 115)], fill=(30, 60, 120), width=3)

    draw.text((75, 150), f"Ref No: {rec['id_number']}", fill=(20, 25, 35), font=f_lbl)
    draw.text((730, 150), f"Date: {rec['date']}", fill=(20, 25, 35), font=f_lbl)

    draw.text((75, 235), "To,", fill=(20, 25, 35), font=f_lbl)
    draw.text((75, 275), f"Name: {rec['name']}", fill=(20, 25, 35), font=f_val)
    draw.text((75, 320), "Address:", fill=(20, 25, 35), font=f_lbl)
    for i, aline in enumerate(rec["address_lines"].split("\n")):
        draw.text((195, 320 + i * 34), aline, fill=(20, 25, 35), font=f_val)

    draw.text((75, 445), "Subject: Confirmation of KYC Identity and Residential Address", fill=(20, 25, 35), font=f_lbl)
    body = [
        f"Dear {rec['name']},",
        "",
        "This is to certify that our branch has completed preliminary KYC intake",
        f"against Reference ID {rec['id_number']} dated {rec['date']}.",
        "Your recorded residential address on file is as listed above.",
        "",
        "Please retain this verification letter for your banking records.",
        "",
        "Sincerely,",
        "Branch Operations Manager",
        "National Trust Bank (Synthetic Sample)",
    ]
    y = 515
    for line in body:
        draw.text((75, y), line, fill=(30, 35, 45), font=f_val)
        y += 40
    return img


def _build_record(rng: random.Random, doc_type: str, idx: int) -> dict[str, str]:
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    street = rng.choice(STREETS)
    city, state, pin = rng.choice(CITIES)
    address_lines = f"{street}\n{city}, {state} - {pin}"
    address = f"{street}, {city}, {state} - {pin}"

    if doc_type == "id_card":
        id_num = _make_pan(rng, name.split()[-1]) if idx % 2 == 0 else _make_aadhaar(rng)
        dt = _make_dob(rng)
    elif doc_type == "form":
        id_num = _make_pan(rng, name.split()[-1]) if idx % 2 == 0 else _make_aadhaar(rng)
        dt = _make_dob(rng)
    elif doc_type == "receipt":
        id_num = f"REC-{rng.randint(100000, 999999)}"
        dt = _make_recent_date(rng)
    else:  # letter
        id_num = f"REF-{2026}-{rng.randint(1000, 9999)}"
        dt = _make_recent_date(rng)

    return {
        "name": name,
        "date": dt,
        "id_number": id_num,
        "address": address,
        "address_lines": address_lines,
    }


def _apply_degradation(img: Image.Image, skew_deg: float = 0.0, blur_radius: float = 0.0) -> Image.Image:
    out = img
    if abs(skew_deg) > 0.1:
        out = out.rotate(skew_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(245, 245, 245))
    if blur_radius > 0.1:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return out


def generate_dataset(output_dir: Path, seed: int = 42) -> Path:
    """Generate train, test (including skewed/blurred/Telugu), and edge-case samples."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    splits = [("train", 10), ("test", 8)]  # 40 train + 32 test across 4 types = 72 docs

    for split_name, per_type in splits:
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for doc_type in ("form", "receipt", "id_card", "letter"):
            for i in range(per_type):
                rec = _build_record(rng, doc_type, i)
                tel_pair = TELUGU_SAMPLES[i % len(TELUGU_SAMPLES)] if (split_name == "test" and i == 7 and doc_type in {"form", "id_card"}) else None

                if doc_type == "id_card":
                    img = _render_id_card(rec, telugu_pair=tel_pair)
                elif doc_type == "form":
                    img = _render_form(rec, telugu_pair=tel_pair)
                elif doc_type == "receipt":
                    img = _render_receipt(rec, rng.choice(MERCHANTS))
                else:
                    img = _render_letter(rec)

                skew = 0.0
                blur = 0.0
                variant = "clean"
                if split_name == "test":
                    if i == 4:
                        skew = rng.choice([-11.5, 11.5])
                        variant = "skewed"
                    elif i == 5:
                        blur = 1.4
                        variant = "blurred"
                    elif i == 6:
                        skew = 8.5
                        blur = 1.1
                        variant = "skewed_and_blurred"
                    elif tel_pair is not None:
                        variant = "telugu_bilingual"

                img = _apply_degradation(img, skew_deg=skew, blur_radius=blur)
                fname = f"{split_name}_{doc_type}_{i:02d}_{variant}.png"
                img_path = split_dir / fname
                img.save(img_path)

                manifest.append(
                    {
                        "id": f"{split_name}_{doc_type}_{i:02d}",
                        "split": split_name,
                        "doc_type": doc_type,
                        "variant": variant,
                        "image_path": str(img_path.relative_to(PROJECT_ROOT)),
                        "ground_truth": {
                            "name": rec["name"],
                            "date": rec["date"],
                            "id_number": rec["id_number"],
                            "address": rec["address"],
                        },
                        "has_telugu": tel_pair is not None,
                    }
                )

    # Edge cases to demonstrate Human Review Queue & validation failures cleanly in demo
    edge_dir = output_dir / "edge_cases"
    edge_dir.mkdir(parents=True, exist_ok=True)

    bad_aadhaar_rec = _build_record(rng, "id_card", 1)
    bad_aadhaar_rec["id_number"] = "4567 8912 3450"  # Deliberately invalid Verhoeff checksum
    img_bad_id = _render_id_card(bad_aadhaar_rec)
    p1 = edge_dir / "edge_invalid_aadhaar_checksum.png"
    img_bad_id.save(p1)

    bad_date_rec = _build_record(rng, "form", 0)
    bad_date_rec["date"] = "31/02/2025"  # Impossible calendar date
    img_bad_date = _render_form(bad_date_rec)
    p2 = edge_dir / "edge_invalid_date_form.png"
    img_bad_date.save(p2)

    heavy_blur_rec = _build_record(rng, "id_card", 0)
    img_heavy_blur = _apply_degradation(_render_id_card(heavy_blur_rec), skew_deg=12.0, blur_radius=2.6)
    p3 = edge_dir / "edge_skewed_heavy_blur_id.png"
    img_heavy_blur.save(p3)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} synthetic documents + 3 edge cases at {output_dir}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic KYC datasets for PS-03.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
