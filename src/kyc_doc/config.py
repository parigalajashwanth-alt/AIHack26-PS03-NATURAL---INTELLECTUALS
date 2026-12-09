"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


def _find_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Application settings for the CPU-only KYC processing pipeline."""

    project_root: Path
    data_dir: Path
    model_dir: Path
    audit_db_path: Path
    audit_log_path: Path
    app_log_path: Path
    ocr_engine: str
    enable_telugu_ocr: bool
    confidence_threshold: float
    min_blur_variance: float
    max_skew_degrees: float
    api_host: str
    api_port: int
    api_base_url: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache runtime configuration from .env and environment."""
    root = _find_project_root()
    load_dotenv(root / ".env")
    is_vercel = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
    writable_root = Path(tempfile.gettempdir()) / "kyc_doc" if is_vercel else root

    def resolve_path(env_key: str, default_rel: str, base_dir: Path = root) -> Path:
        raw = os.getenv(env_key, default_rel)
        p = Path(raw)
        return p if p.is_absolute() else (base_dir / p)

    return Settings(
        project_root=root,
        data_dir=resolve_path("DATA_DIR", "data", writable_root),
        model_dir=resolve_path("MODEL_DIR", "models", root),
        audit_db_path=resolve_path("AUDIT_DB_PATH", "data/audit/kyc_audit.db", writable_root),
        audit_log_path=resolve_path("AUDIT_LOG_PATH", "data/audit/audit_trail.jsonl", writable_root),
        app_log_path=resolve_path("APP_LOG_PATH", "data/audit/app.log", writable_root),
        ocr_engine=os.getenv("OCR_ENGINE", "auto").strip().lower(),
        enable_telugu_ocr=os.getenv("ENABLE_TELUGU_OCR", "true").strip().lower() in {"1", "true", "yes"},
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.80")),
        min_blur_variance=float(os.getenv("MIN_BLUR_VARIANCE", "60.0")),
        max_skew_degrees=float(os.getenv("MAX_SKEW_DEGREES", "25.0")),
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("API_PORT", "8000")),
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
    )
