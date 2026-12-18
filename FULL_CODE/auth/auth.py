"""Secure authentication and PBKDF2-HMAC-SHA256 credential management.

Credentials are NEVER hardcoded in source code and NEVER stored in plaintext.
Configuration sources (checked in priority order):
1. Environment variables: VOS_AUTH_USERS_JSON or (VOS_ADMIN_USER / VOS_ADMIN_EMAIL / VOS_ADMIN_PASSWORD_HASH)
2. Streamlit secrets: st.secrets["auth"] (from .streamlit/secrets.toml)
3. External local hashed store: .vos_auth.json (gitignored, created via setup_admin.py or first-run UI)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any, Optional

from FULL_CODE.utils.config import PROJECT_ROOT

AUTH_STORE_PATH = PROJECT_ROOT / ".vos_auth.json"
HASH_PREFIX = "pbkdf2_sha256"
DEFAULT_ITERATIONS = 240_000


def hash_password(password: str, iterations: int = DEFAULT_ITERATIONS) -> str:
    """Hash a password with a cryptographically random 16-byte salt using PBKDF2-HMAC-SHA256."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{HASH_PREFIX}${iterations}${salt.hex()}${dk.hex()}"


def verify_password(password: str, encoded_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash in constant time."""
    if not password or not encoded_hash:
        return False
    try:
        algo, iter_str, salt_hex, hash_hex = str(encoded_hash).strip().split("$", 3)
        if algo != HASH_PREFIX:
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except Exception:
        return False

    computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(computed, expected)


def _read_streamlit_secrets() -> dict[str, Any]:
    """Safely read Streamlit secrets without failing outside a Streamlit runtime or when secrets.toml is absent."""
    try:
        import streamlit as st

        if "auth" in st.secrets:
            return dict(st.secrets["auth"])
    except Exception:
        return {}
    return {}


def load_configured_users(
    store_path: Optional[Path] = None,
    secrets_override: Optional[dict[str, Any]] = None,
) -> list[dict[str, str]]:
    """Load hashed user records from env vars, Streamlit secrets, or external .vos_auth.json."""
    users: list[dict[str, str]] = []

    # 1. Environment variable JSON list
    raw_json = os.environ.get("VOS_AUTH_USERS_JSON", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and item.get("password_hash"):
                        users.append(
                            {
                                "username": str(item.get("username", "")).strip(),
                                "email": str(item.get("email", "")).strip(),
                                "role": str(item.get("role", "Operations User")).strip(),
                                "password_hash": str(item["password_hash"]).strip(),
                            }
                        )
        except Exception:
            pass

    # 1b. Single admin via environment variables
    env_hash = os.environ.get("VOS_ADMIN_PASSWORD_HASH", "").strip()
    env_user = os.environ.get("VOS_ADMIN_USER", "").strip()
    env_email = os.environ.get("VOS_ADMIN_EMAIL", "").strip()
    if env_hash and (env_user or env_email):
        users.append(
            {
                "username": env_user or env_email,
                "email": env_email or env_user,
                "role": os.environ.get("VOS_ADMIN_ROLE", "Operations Admin").strip(),
                "password_hash": env_hash,
            }
        )

    # 2. Streamlit secrets [auth]
    sec = secrets_override if secrets_override is not None else _read_streamlit_secrets()
    if sec and sec.get("password_hash") and "REPLACE_WITH" not in str(sec.get("password_hash")):
        if isinstance(sec.get("users"), list):
            for item in sec["users"]:
                if isinstance(item, dict) and item.get("password_hash"):
                    users.append(
                        {
                            "username": str(item.get("username", "")).strip(),
                            "email": str(item.get("email", "")).strip(),
                            "role": str(item.get("role", "Operations User")).strip(),
                            "password_hash": str(item["password_hash"]).strip(),
                        }
                    )
        else:
            users.append(
                {
                    "username": str(sec.get("username", "")).strip(),
                    "email": str(sec.get("email", "")).strip(),
                    "role": str(sec.get("role", "Operations Admin")).strip(),
                    "password_hash": str(sec["password_hash"]).strip(),
                }
            )

    # 3. External local hashed store (.vos_auth.json)
    target = store_path if store_path is not None else AUTH_STORE_PATH
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            for item in data.get("users", []):
                if isinstance(item, dict) and item.get("password_hash"):
                    users.append(
                        {
                            "username": str(item.get("username", "")).strip(),
                            "email": str(item.get("email", "")).strip(),
                            "role": str(item.get("role", "Operations User")).strip(),
                            "password_hash": str(item["password_hash"]).strip(),
                        }
                    )
        except Exception:
            pass

    return users


def has_configured_users(store_path: Optional[Path] = None) -> bool:
    return len(load_configured_users(store_path=store_path)) > 0


def save_local_user(
    username: str,
    email: str,
    password: str,
    role: str = "Operations Admin",
    store_path: Optional[Path] = None,
) -> dict[str, str]:
    """Create or update a user in the external hashed .vos_auth.json store."""
    uname = username.strip()
    mail = email.strip()
    if not uname:
        raise ValueError("Username is required.")
    if "@" not in mail or "." not in mail:
        raise ValueError("A valid email address is required.")

    pw_hash = hash_password(password)
    target = store_path if store_path is not None else AUTH_STORE_PATH
    existing: list[dict[str, str]] = []
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8")).get("users", [])
        except Exception:
            existing = []

    updated = [
        u
        for u in existing
        if u.get("username", "").lower() != uname.lower()
        and u.get("email", "").lower() != mail.lower()
    ]
    new_record = {
        "username": uname,
        "email": mail,
        "role": role.strip() or "Operations Admin",
        "password_hash": pw_hash,
    }
    updated.append(new_record)
    target.write_text(json.dumps({"users": updated}, indent=2), encoding="utf-8")
    return {"username": uname, "email": mail, "role": new_record["role"]}


def authenticate_user(
    identifier: str,
    password: str,
    store_path: Optional[Path] = None,
    secrets_override: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, str]]:
    """Authenticate by username or email against configured hashed accounts.

    Returns public user info dict (without password_hash) on success, or None on failure.
    """
    ident = str(identifier or "").strip().lower()
    if not ident or not password:
        return None

    users = load_configured_users(store_path=store_path, secrets_override=secrets_override)
    for u in users:
        uname = u.get("username", "").strip().lower()
        mail = u.get("email", "").strip().lower()
        if ident in {uname, mail} and verify_password(password, u.get("password_hash", "")):
            return {
                "username": u.get("username") or u.get("email"),
                "email": u.get("email") or u.get("username"),
                "role": u.get("role", "Operations User"),
            }
    return None
