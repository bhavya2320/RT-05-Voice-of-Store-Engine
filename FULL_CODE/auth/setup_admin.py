"""CLI helper to create an initial administrator account or print a PBKDF2 password hash.

Usage:
    python FULL_CODE/auth/setup_admin.py --username admin --email admin@saffronretail.example --password YourStrongPassword
    python FULL_CODE/auth/setup_admin.py --print-hash --password YourStrongPassword
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from FULL_CODE.auth.auth import AUTH_STORE_PATH, hash_password, save_local_user


def main() -> None:
    ap = argparse.ArgumentParser(description="Configure Voice-of-Store Engine administrator credentials securely.")
    ap.add_argument("--username", default="admin", help="Administrator username")
    ap.add_argument("--email", default="admin@saffronretail.example", help="Administrator email")
    ap.add_argument("--role", default="Operations Admin", help="Display role")
    ap.add_argument("--password", default=None, help="Password (prompted securely if omitted)")
    ap.add_argument("--print-hash", action="store_true", help="Only print PBKDF2 hash for env/secrets.toml")
    args = ap.parse_args()

    pw = args.password or getpass.getpass("Enter administrator password (min 6 chars): ")
    if args.print_hash:
        print(hash_password(pw))
        return

    user = save_local_user(
        username=args.username,
        email=args.email,
        password=pw,
        role=args.role,
    )
    print(f"Configured user '{user['username']}' ({user['email']}) in {AUTH_STORE_PATH.name} (hashed with PBKDF2-HMAC-SHA256).")


if __name__ == "__main__":
    main()
