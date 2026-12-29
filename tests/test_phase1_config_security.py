"""Tests for Phase 1: Configuration, Security, Privacy Sanitization, and Safe Serialization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from automl_agent.config import load_settings
from automl_agent.security import (
    SecurityValidationError,
    assert_no_disallowed_llm_keys,
    contains_forbidden_code,
    load_model_safely,
    sanitize_for_llm,
    save_model_safely,
    validate_csv_upload,
    validate_dataframe_loaded,
)


def test_settings_load_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    s = load_settings()
    assert not s.has_gemini_key
    assert s.default_cv_folds >= 2


def test_validate_csv_upload_rejects_bad_extensions_and_empty() -> None:
    with pytest.raises(SecurityValidationError):
        validate_csv_upload(b"a,b\n1,2\n", "script.py")
    with pytest.raises(SecurityValidationError):
        validate_csv_upload(b"", "empty.csv")
    with pytest.raises(SecurityValidationError):
        validate_csv_upload(b"a,b\n1,2\n", "big.csv", max_upload_mb=0.000001)
    validate_csv_upload(b"a,b\n1,2\n", "valid.csv")


def test_validate_dataframe_loaded_checks() -> None:
    small = pd.DataFrame({"a": [1, 2], "target": [0, 1]})
    with pytest.raises(SecurityValidationError):
        validate_dataframe_loaded(small, "target")
    single_cls = pd.DataFrame({"a": range(20), "target": [0] * 20})
    with pytest.raises(SecurityValidationError):
        validate_dataframe_loaded(single_cls, "target")


def test_privacy_sanitization_strips_raw_and_secret_keys() -> None:
    dirty = {
        "dataset_name": "demo",
        "raw_rows": [{"ssn": "123"}],
        "X_test": [[1, 2, 3]],
        "nested": {"gemini_api_key": "secret", "cv_score": 0.91},
    }
    cleaned = sanitize_for_llm(dirty)
    assert "raw_rows" not in cleaned
    assert "X_test" not in cleaned
    assert "gemini_api_key" not in cleaned["nested"]
    assert cleaned["nested"]["cv_score"] == 0.91
    assert_no_disallowed_llm_keys(cleaned)

    with pytest.raises(SecurityValidationError):
        assert_no_disallowed_llm_keys(dirty)


def test_forbidden_code_detection() -> None:
    assert contains_forbidden_code({"reason": "import os; os.system('ls')"}) is not None
    assert contains_forbidden_code({"objective": "eval('1+1')"}) is not None
    assert contains_forbidden_code({"param": "__class__"}) is not None
    assert contains_forbidden_code({"reason": "Try Random Forest to reduce bias."}) is None


def test_safe_skops_serialization_roundtrip(tmp_path: Path) -> None:
    import numpy as np

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.9, 0.1]])
    y = np.array([0, 1, 0, 1])
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())])
    pipe.fit(X, y)

    out = save_model_safely(pipe, tmp_path / "model.skops", metadata={"score": 1.0})
    assert out.exists()
    assert out.with_suffix(".meta.json").exists()

    loaded = load_model_safely(out)
    preds = loaded.predict(X)
    assert list(preds) == list(y)

    bad_file = tmp_path / "bad.pkl"
    bad_file.write_bytes(b"not a skops file")
    with pytest.raises(SecurityValidationError):
        load_model_safely(bad_file)
