"""Security, privacy sanitization, file validation, and safe model serialization."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import skops.io as sio

from automl_agent.logging_config import get_logger

logger = get_logger("security")


class SecurityValidationError(ValueError):
    """Raised when a file, input payload, or model artifact violates safety rules."""


class TestSetIsolationError(RuntimeError):
    """Raised when any component attempts premature or repeated test-set access."""


MAX_CLASSIFICATION_CLASSES = 100
MAX_ONEHOT_CATEGORIES = 30



# Patterns indicating attempted code execution or path traversal inside LLM payloads
_FORBIDDEN_CODE_PATTERNS = [
    re.compile(r"\b(eval|exec|compile|__import__|globals|locals|getattr|setattr)\s*\(", re.I),
    re.compile(r"\b(import|from)\s+(os|sys|subprocess|shutil|socket|pickle|pathlib)\b", re.I),
    re.compile(r"\b(os\.system|subprocess\.|open\s*\()", re.I),
    re.compile(r"__[a-zA-Z0-9_]+__"),
]

# Keys that must never leave the machine toward an external LLM provider
_DISALLOWED_LLM_KEYS = {
    "raw_rows",
    "sample_rows",
    "sample_records",
    "dataframe",
    "df",
    "x_train",
    "y_train",
    "x_test",
    "y_test",
    "x_val",
    "y_val",
    "test_data",
    "raw_data",
    "records",
    "api_key",
    "gemini_api_key",
}


def compute_dataset_id(df: pd.DataFrame, target_column: str, dataset_name: str) -> str:
    """Compute a deterministic identifier from schema and aggregate stats (not raw PII)."""
    hasher = hashlib.sha256()
    hasher.update(dataset_name.encode("utf-8"))
    hasher.update(target_column.encode("utf-8"))
    hasher.update(str(df.shape).encode("utf-8"))
    for col in df.columns:
        hasher.update(f"{col}:{df[col].dtype}:{df[col].isna().sum()}".encode("utf-8"))
    return hasher.hexdigest()[:16]


def validate_csv_upload(
    file_path_or_bytes: Path | bytes | None,
    filename: str,
    max_upload_mb: float = 500.0,
    size_bytes: int | None = None,
) -> None:
    """Validate uploaded CSV extension, size, and non-empty content."""
    clean_name = Path(filename).name
    if not clean_name.lower().endswith(".csv"):
        raise SecurityValidationError(
            f"Unsupported file type for '{clean_name}'. Only .csv files are permitted."
        )
    if ".." in filename or "/" in filename.replace("\\", "/") and filename.startswith(".."):
        raise SecurityValidationError("Invalid filename path traversal detected.")

    if size_bytes is not None:
        actual_size = int(size_bytes)
    elif isinstance(file_path_or_bytes, (bytes, bytearray)):
        actual_size = len(file_path_or_bytes)
    elif file_path_or_bytes is not None:
        path = Path(file_path_or_bytes)
        if not path.exists() or not path.is_file():
            raise SecurityValidationError(f"CSV file not found: {clean_name}")
        actual_size = path.stat().st_size
    else:
        raise SecurityValidationError("No CSV file content provided.")

    if actual_size == 0:
        raise SecurityValidationError("Uploaded CSV file is empty.")

    max_bytes = int(max_upload_mb * 1024 * 1024)
    if actual_size > max_bytes:
        raise SecurityValidationError(
            f"File size ({actual_size / (1024*1024):.2f} MB) exceeds limit ({max_upload_mb} MB)."
        )


def validate_dataframe_loaded(df: pd.DataFrame, target_column: str) -> None:
    """Ensure loaded DataFrame is viable for ML experimentation."""
    if df.empty or len(df) < 10:
        raise SecurityValidationError(
            f"Dataset must have at least 10 rows (got {len(df)})."
        )
    if df.shape[1] < 2:
        raise SecurityValidationError(
            f"Dataset must have at least 2 columns (target + features), got {df.shape[1]}."
        )
    if target_column not in df.columns:
        raise SecurityValidationError(
            f"Target column '{target_column}' not found in dataset columns."
        )
    if df[target_column].dropna().nunique() < 2:
        raise SecurityValidationError(
            f"Target column '{target_column}' must contain at least 2 distinct non-null values."
        )


def suggest_target_columns(df: pd.DataFrame, max_items: int = 8) -> dict[str, list[str]]:
    """Suggest likely classification and regression target columns for user guidance."""
    sample_df = df.sample(n=10_000, random_state=42) if len(df) > 10_000 else df
    cls_candidates: list[str] = []
    reg_candidates: list[str] = []
    for col in sample_df.columns:
        s = sample_df[col].dropna()
        n_uniq = int(s.nunique())
        if 2 <= n_uniq <= 20:
            cls_candidates.append(str(col))
        elif pd.api.types.is_numeric_dtype(s) and n_uniq > 20 and n_uniq < len(s):
            reg_candidates.append(str(col))
    return {
        "classification": cls_candidates[:max_items],
        "regression": reg_candidates[:max_items],
    }


def sanitize_filename(name: str) -> str:
    """Produce a safe filename slug without path traversal characters."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).name).strip("._")
    return slug or "artifact"


def contains_forbidden_code(value: Any) -> str | None:
    """Recursively inspect LLM-supplied fields for code-injection strings."""
    if isinstance(value, str):
        for pattern in _FORBIDDEN_CODE_PATTERNS:
            if pattern.search(value):
                return f"Forbidden code-like pattern detected: '{pattern.pattern}'"
    elif isinstance(value, dict):
        for k, v in value.items():
            key_hit = contains_forbidden_code(str(k))
            if key_hit:
                return key_hit
            val_hit = contains_forbidden_code(v)
            if val_hit:
                return val_hit
    elif isinstance(value, (list, tuple)):
        for item in value:
            hit = contains_forbidden_code(item)
            if hit:
                return hit
    return None


def sanitize_for_llm(payload: Any) -> Any:
    """Recursively strip any raw-row, test-set, or secret keys before LLM calls.

    This enforces privacy minimization in code (note: this is an engineering
    data-minimization control, not a cryptographic privacy proof).
    """
    if isinstance(payload, dict):
        cleaned: dict[str, Any] = {}
        for k, v in payload.items():
            if str(k).strip().lower() in _DISALLOWED_LLM_KEYS:
                logger.warning("Stripped disallowed key '%s' from LLM payload", k)
                continue
            cleaned[k] = sanitize_for_llm(v)
        return cleaned
    if isinstance(payload, list):
        return [sanitize_for_llm(item) for item in payload]
    if isinstance(payload, (str, int, float, bool)) or payload is None:
        return payload
    return str(payload)


def assert_no_disallowed_llm_keys(payload: Any) -> None:
    """Raise SecurityValidationError if payload contains prohibited raw/secret keys."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k).strip().lower() in _DISALLOWED_LLM_KEYS:
                raise SecurityValidationError(
                    f"Privacy violation: key '{k}' is not permitted in LLM context."
                )
            assert_no_disallowed_llm_keys(v)
    elif isinstance(payload, list):
        for item in payload:
            assert_no_disallowed_llm_keys(item)


# ---------------------------------------------------------------------------
# Safe Model Serialization via skops (avoids unsafe arbitrary pickle loading)
# ---------------------------------------------------------------------------

_TRUSTED_SKOPS_PREFIXES = (
    "sklearn.",
    "numpy.",
    "builtins.",
    "scipy.",
    "collections.",
)


def _is_trusted_type(type_name: str) -> bool:
    return any(type_name.startswith(prefix) for prefix in _TRUSTED_SKOPS_PREFIXES)


def save_model_safely(
    model: Any,
    output_path: Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a trained scikit-learn pipeline safely using skops plus JSON metadata."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix != ".skops":
        output_path = output_path.with_suffix(".skops")

    sio.dump(model, output_path)
    if metadata is not None:
        meta_path = output_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return output_path


def load_model_safely(model_path: Path) -> Any:
    """Load a skops model only after verifying all referenced types are allow-listed."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise SecurityValidationError(f"Model artifact not found: {model_path.name}")
    if model_path.suffix != ".skops":
        raise SecurityValidationError(
            f"Refusing to load non-.skops model file '{model_path.name}'."
        )

    untrusted = sio.get_untrusted_types(file=model_path)
    disallowed = [t for t in untrusted if not _is_trusted_type(t)]
    if disallowed:
        raise SecurityValidationError(
            f"Model artifact contains untrusted types and will not be loaded: {disallowed}"
        )
    return sio.load(model_path, trusted=untrusted)
