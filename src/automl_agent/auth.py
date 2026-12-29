"""Local SQLite authentication store using stdlib scrypt password hashing.

No plaintext passwords or hardcoded credentials are stored anywhere.
Each user receives a unique random 16-byte salt verified in constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from automl_agent.schemas import utc_now_iso

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_DKLEN = 64


class AuthError(ValueError):
    """Raised on invalid registration details or failed authentication."""


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: int
    full_name: str
    email: str
    role: str
    created_at: str


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_DKLEN,
    )
    return digest.hex(), salt.hex()


def _verify_password(password: str, expected_hash_hex: str, salt_hex: str) -> bool:
    candidate_hex, _ = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(candidate_hex, expected_hash_hex)


class AuthStore:
    """Persistent user authentication backed by SQLite."""

    def __init__(self, db_path: Path | str = "data/agent_memory.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL DEFAULT 'member',
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT
                );
                """
            )

    def user_count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        return int(row["cnt"]) if row else 0

    def register_user(
        self,
        full_name: str,
        email: str,
        password: str,
        role: str = "member",
    ) -> AuthenticatedUser:
        clean_name = full_name.strip()
        clean_email = email.strip().lower()
        if len(clean_name) < 2:
            raise AuthError("Enter your full name (at least 2 characters).")
        if not _EMAIL_RE.match(clean_email):
            raise AuthError("Enter a valid email address.")
        if len(password) < 8:
            raise AuthError("Password must be at least 8 characters long.")

        pw_hash, pw_salt = _hash_password(password)
        now = utc_now_iso()
        assigned_role = "owner" if self.user_count() == 0 else role
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO users (
                        full_name, email, role, password_hash,
                        password_salt, created_at, last_login_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean_name, clean_email, assigned_role, pw_hash, pw_salt, now, now),
                )
                uid = int(cur.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise AuthError("An account with this email already exists.") from exc

        return AuthenticatedUser(
            user_id=uid,
            full_name=clean_name,
            email=clean_email,
            role=assigned_role,
            created_at=now,
        )

    def authenticate(self, email: str, password: str) -> AuthenticatedUser:
        clean_email = email.strip().lower()
        if not clean_email or not password:
            raise AuthError("Email and password are required.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if row is None or not _verify_password(
                password, row["password_hash"], row["password_salt"]
            ):
                raise AuthError("Invalid email or password.")

            conn.execute(
                "UPDATE users SET last_login_at = ? WHERE id = ?",
                (utc_now_iso(), row["id"]),
            )

        return AuthenticatedUser(
            user_id=int(row["id"]),
            full_name=str(row["full_name"]),
            email=str(row["email"]),
            role=str(row["role"]),
            created_at=str(row["created_at"]),
        )
