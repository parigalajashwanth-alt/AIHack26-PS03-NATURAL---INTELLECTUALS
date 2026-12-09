"""CPU-fast OpenCV preprocessing for skewed, blurred, and low-contrast KYC scans."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .schemas import QualityMetrics


def load_image_bgr(source: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Decode an image path, raw bytes, or array into a 3-channel BGR numpy array."""
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        if source.shape[2] == 4:
            return cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
        return source.copy()

    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image from path: {source}")
        return img

    if isinstance(source, (bytes, bytearray)):
        buf = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes.")
        return img

    raise TypeError(f"Unsupported image source type: {type(source)}")


def _normalize_resolution(img: np.ndarray, min_width: int = 900, max_width: int = 1800) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("Empty image dimensions.")
    if w > max_width:
        scale = max_width / float(w)
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    if w < min_width:
        scale = min(2.0, min_width / float(w))
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return img


def estimate_skew_angle(gray: np.ndarray, max_skew_degrees: float = 25.0) -> float:
    """Estimate dominant document text skew angle in degrees using connected text bands."""
    # Invert binary so dark ink becomes white foreground
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Connect nearby glyphs horizontally into line blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []

    img_area = gray.shape[0] * gray.shape[1]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 150 or area > 0.25 * img_area:
            continue
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), angle = rect
        if rw < 1 or rh < 1:
            continue

        # Normalize minAreaRect angle to [-45, 45] along longest side
        if rw < rh:
            rw, rh = rh, rw
            angle = angle + 90.0
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0

        aspect = rw / max(rh, 1.0)
        if aspect >= 2.2 and abs(angle) <= max_skew_degrees:
            angles.append(float(angle))

    if len(angles) < 3:
        return 0.0

    arr = np.array(angles, dtype=np.float32)
    median_angle = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median_angle)))
    # Reject noisy estimates when lines do not agree on orientation
    if mad > 4.0:
        return 0.0
    return round(median_angle, 2)


def rotate_image_bound(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around its center with white padding and expanded canvas."""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    # Positive angle_deg means text tilted clockwise (+y downwards), so rotate by +angle_deg?
    # In OpenCV getRotationMatrix2D, positive angle rotates counter-clockwise.
    # Let's correct by `angle_deg` directly: if a line slopes down to the right (+angle),
    # rotating counter-clockwise (+angle) brings it horizontal.
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        img,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def compute_blur_variance(gray: np.ndarray) -> float:
    """Measure edge sharpness using variance of Laplacian (lower = blurrier)."""
    return float(round(cv2.Laplacian(gray, cv2.CV_64F).var(), 2))


def sharpen_and_enhance(img: np.ndarray) -> np.ndarray:
    """Upscale slightly if compact, apply CLAHE contrast normalization, and gentle unsharp mask."""
    h, w = img.shape[:2]
    work = img
    if w < 1500:
        scale = min(1.4, 1500.0 / float(w))
        work = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=0.9)
    sharpened = cv2.addWeighted(enhanced, 1.28, blurred, -0.28, 0)
    return sharpened


def preprocess_document(
    source: str | Path | bytes | np.ndarray,
    min_blur_variance: float = 60.0,
    max_skew_degrees: float = 25.0,
) -> tuple[np.ndarray, QualityMetrics]:
    """Normalize size, deskew tilted scans, and sharpen blurry scans for CPU OCR."""
    raw = load_image_bgr(source)
    norm = _normalize_resolution(raw)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)

    blur_var = compute_blur_variance(gray)
    is_blurry = blur_var < min_blur_variance

    skew_angle = estimate_skew_angle(gray, max_skew_degrees=max_skew_degrees)
    deskewed = False
    processed = norm
    if abs(skew_angle) >= 0.8:
        processed = rotate_image_bound(processed, skew_angle)
        deskewed = True

    sharpened = False
    if is_blurry:
        processed = sharpen_and_enhance(processed)
        sharpened = True

    h, w = processed.shape[:2]
    metrics = QualityMetrics(
        skew_angle_deg=skew_angle,
        deskewed=deskewed,
        blur_variance=blur_var,
        is_blurry=is_blurry,
        sharpened=sharpened,
        image_width=w,
        image_height=h,
    )
    return processed, metrics
