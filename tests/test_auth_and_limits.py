"""Tests for local SQLite scrypt authentication and 500 MB upload limit."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from automl_agent.auth import AuthError, AuthStore
from automl_agent.config import load_settings
from automl_agent.security import validate_csv_upload


def test_default_upload_limit_is_500_mb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    s = load_settings()
    assert s.max_upload_mb == 500.0
    # Default argument accepts valid small CSV
    validate_csv_upload(b"a,b\n1,2\n", "ok.csv")


def test_auth_store_register_and_authenticate(tmp_path: Path) -> None:
    db = tmp_path / "auth.db"
    store = AuthStore(db)
    assert store.user_count() == 0

    user = store.register_user("Chandu B", "Chandu@Example.com", "StrongPass123!")
    assert user.email == "chandu@example.com"
    assert user.role == "owner"
    assert store.user_count() == 1

    # Password is stored hashed with random salt, never plaintext
    conn = sqlite3.connect(str(db))
    row = conn.execute("SELECT password_hash, password_salt FROM users").fetchone()
    conn.close()
    assert row is not None
    assert "StrongPass123!" not in row[0]
    assert len(row[1]) == 32  # 16 random bytes hex

    # Duplicate email rejected
    with pytest.raises(AuthError):
        store.register_user("Other", "chandu@example.com", "AnotherPass123!")

    # Weak password rejected
    with pytest.raises(AuthError):
        store.register_user("Short", "short@example.com", "12345")

    # Wrong password rejected
    with pytest.raises(AuthError):
        store.authenticate("chandu@example.com", "WrongPassword!")

    # Valid login succeeds
    authed = store.authenticate("chandu@example.com", "StrongPass123!")
    assert authed.user_id == user.user_id
    assert authed.full_name == "Chandu B"
