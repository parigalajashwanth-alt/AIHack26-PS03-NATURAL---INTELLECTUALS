"""Document type classifier (form, receipt, id_card, letter) using CPU ML + layout features."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .schemas import DocumentType, OCRToken

DOC_TYPES: tuple[DocumentType, ...] = ("form", "receipt", "id_card", "letter")

_KEYWORD_RULES: dict[DocumentType, tuple[str, ...]] = {
    "id_card": (
        "income tax",
        "permanent account number",
        "government of india",
        "unique identification",
        "uidai",
        "aadhaar",
        "identity card",
        "voter",
        "driving licence",
        "dob",
        "date of birth",
        "passport",
        "pan card",
        "kyc card",
    ),
    "receipt": (
        "receipt",
        "invoice",
        "tax invoice",
        "gst",
        "gstin",
        "subtotal",
        "total",
        "grand total",
        "cash",
        "paid",
        "amount",
        "qty",
        "bill no",
        "txn",
        "thank you",
    ),
    "letter": (
        "dear ",
        "subject:",
        "to whom it may concern",
        "this is to certify",
        "sincerely",
        "yours faithfully",
        "regards",
        "ref no",
        "verification letter",
        "bank branch",
        "residing at",
    ),
    "form": (
        "application form",
        "kyc form",
        "customer information",
        "applicant",
        "signature",
        "declaration",
        "tick",
        "section",
        "permanent address",
        "correspondence address",
        "account opening",
        "form no",
    ),
}


def compute_layout_features(tokens: list[OCRToken], width: int, height: int) -> np.ndarray:
    """Compute scale-invariant geometric layout feature vector from OCR tokens."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    aspect_ratio = w / h

    if not tokens:
        return np.array([aspect_ratio, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    token_count = len(tokens)
    line_ids = {t.line_id for t in tokens}
    line_count = max(1, len(line_ids))
    heights = [(t.bbox[3] - t.bbox[1]) / h for t in tokens]
    widths = [(t.bbox[2] - t.bbox[0]) / w for t in tokens]

    digit_tokens = sum(1 for t in tokens if sum(c.isdigit() for c in t.text) > len(t.text) * 0.4)
    right_half = sum(1 for t in tokens if ((t.bbox[0] + t.bbox[2]) / 2.0) > (0.5 * w))

    return np.array(
        [
            aspect_ratio,
            min(1.0, token_count / 80.0),
            min(1.0, line_count / 45.0),
            float(np.mean(heights)),
            float(np.mean(widths)),
            digit_tokens / token_count,
            right_half / token_count,
        ],
        dtype=np.float32,
    )


def classify_document_baseline(
    tokens: list[OCRToken],
    width: int,
    height: int,
) -> tuple[DocumentType, float]:
    """Simple keyword-matching baseline classifier for benchmark comparison."""
    full_text = " ".join(t.text.lower() for t in tokens)
    scores: dict[DocumentType, float] = {dt: 0.1 for dt in DOC_TYPES}

    for doc_type, kws in _KEYWORD_RULES.items():
        for kw in kws:
            if kw in full_text:
                scores[doc_type] += 1.0

    # Mild aspect ratio hint for landscape ID cards
    if height > 0 and (width / height) > 1.25:
        scores["id_card"] += 0.6

    total = sum(scores.values())
    best_type = max(scores, key=lambda k: scores[k])
    conf = min(0.99, max(0.25, scores[best_type] / total))
    return best_type, round(conf, 4)


class HybridDocumentClassifier:
    """Trained TF-IDF + layout feature document classifier with keyword fallback."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self._bundle: dict[str, Any] | None = None
        if model_path and model_path.exists():
            self._bundle = joblib.load(model_path)

    @property
    def is_trained_model_loaded(self) -> bool:
        return self._bundle is not None

    def predict(self, tokens: list[OCRToken], width: int, height: int) -> tuple[DocumentType, float]:
        """Classify document type and return calibrated confidence."""
        if self._bundle is None:
            return classify_document_baseline(tokens, width, height)

        text = " ".join(t.text for t in tokens)
        tfidf: TfidfVectorizer = self._bundle["tfidf"]
        clf: LogisticRegression = self._bundle["clf"]

        x_text = tfidf.transform([text]).toarray()
        x_layout = compute_layout_features(tokens, width, height).reshape(1, -1)
        x = np.hstack([x_text, x_layout])

        probs = clf.predict_proba(x)[0]
        classes: list[str] = list(clf.classes_)
        best_idx = int(np.argmax(probs))
        pred_type = classes[best_idx]
        ml_conf = float(probs[best_idx])

        # Blend slightly with keyword prior to prevent confidence collapse on short samples
        kw_type, kw_conf = classify_document_baseline(tokens, width, height)
        if kw_type == pred_type:
            final_conf = max(ml_conf, 0.5 * ml_conf + 0.5 * kw_conf)
        else:
            final_conf = ml_conf
        return pred_type, round(min(0.999, max(0.01, final_conf)), 4)  # type: ignore[return-value]


def train_document_classifier(
    texts: list[str],
    layout_vectors: list[np.ndarray],
    labels: list[str],
    output_path: Path,
) -> dict[str, Any]:
    """Train and persist lightweight CPU document type classifier (<5 MB)."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=1200, sublinear_tf=True, lowercase=True)
    x_text = tfidf.fit_transform(texts).toarray()
    x_layout = np.vstack(layout_vectors)
    x = np.hstack([x_text, x_layout])

    clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")
    clf.fit(x, labels)

    bundle = {"tfidf": tfidf, "clf": clf, "classes": list(clf.classes_)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return bundle
