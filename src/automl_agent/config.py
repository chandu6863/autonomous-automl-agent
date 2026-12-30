"""Centralized configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Project root: src/automl_agent/config.py -> repo root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load .env once if present (does not override already-set environment vars)
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseModel):
    """Runtime settings for the Autonomous AutoML Agent."""

    # LLM configuration (never hardcoded; read from environment)
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    llm_provider: Literal["gemini", "fallback"] = Field(default="gemini")
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    # Budget & experiment defaults
    default_max_experiments: int = Field(default=8, ge=1, le=50)
    default_max_model_fits: int = Field(default=80, ge=5, le=2000)
    default_max_wall_clock_seconds: float = Field(default=300.0, gt=0)
    default_cv_folds: int = Field(default=5, ge=2, le=10)
    default_random_seed: int = Field(default=42)
    default_test_size: float = Field(default=0.20, gt=0.05, lt=0.5)
    default_min_improvement_delta: float = Field(default=0.0005, ge=0.0)

    # Paths & security limits
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    sqlite_db_path: Path = Field(default=PROJECT_ROOT / "data" / "agent_memory.db")
    max_upload_mb: float = Field(default=500.0, gt=0)

    # Logging
    log_level: str = Field(default="INFO")

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "models").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "benchmarks").mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)


def _resolve_path(raw: str, base: Path = PROJECT_ROOT) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else base / path


def load_settings() -> Settings:
    """Build Settings from current process environment."""
    provider_raw = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    provider: Literal["gemini", "fallback"] = (
        "fallback" if provider_raw == "fallback" else "gemini"
    )
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    if api_key is not None and not api_key.strip():
        api_key = None

    data_dir = _resolve_path(os.getenv("DATA_DIR", "data"))
    sqlite_db_path = _resolve_path(
        os.getenv("SQLITE_DB_PATH", str(Path("data") / "agent_memory.db"))
    )

    return Settings(
        gemini_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        llm_provider=provider,
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        default_max_experiments=int(os.getenv("DEFAULT_MAX_EXPERIMENTS", "8")),
        default_max_model_fits=int(os.getenv("DEFAULT_MAX_MODEL_FITS", "80")),
        default_max_wall_clock_seconds=float(
            os.getenv("DEFAULT_MAX_WALL_CLOCK_SECONDS", "300")
        ),
        default_cv_folds=int(os.getenv("DEFAULT_CV_FOLDS", "5")),
        default_random_seed=int(os.getenv("DEFAULT_RANDOM_SEED", "42")),
        default_test_size=float(os.getenv("DEFAULT_TEST_SIZE", "0.20")),
        default_min_improvement_delta=float(
            os.getenv("DEFAULT_MIN_IMPROVEMENT_DELTA", "0.002")
        ),
        data_dir=data_dir,
        sqlite_db_path=sqlite_db_path,
        max_upload_mb=float(os.getenv("MAX_UPLOAD_MB", "500")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
