"""
Officer login + role-gated access, and software-tamper escalation.

Design choices (this is a hackathon prototype, not a production auth system
-- see README for what a real deployment would need instead):
  - Users stored in a local JSON file with PBKDF2-HMAC password hashes
    (stdlib only, no extra dependency / no compiled wheel needed).
  - Sessions are opaque random tokens kept in memory, sent back as an
    httpOnly cookie. Restarting the server logs everyone out (fine for a
    demo; a real deployment would want persistent, revocable sessions).
  - Two roles:
      "officer"   - day-to-day screener: view feeds, confirm/dismiss alerts,
                    start live/upload video, switch zones.
      "commander" - higher authority: everything an officer can do, PLUS
                    sees the Security Log and is the one who gets notified
                    when settings are changed or the software itself is
                    tampered with.
  - "Software is being changed" is covered two ways:
      1. Any live change to detection/alert thresholds via /api/config
         (PUT) is logged and raises a CRITICAL security event, regardless
         of who made it or whether they were authorized -- a commander
         should always know the system's behavior changed.
      2. A background integrity check re-hashes config.py (and app.py) and
         raises a CRITICAL "CONFIG FILE TAMPERED" event if either changes
         on disk without going through the API at all (someone editing the
         file directly, or a compromised/replaced build).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import config

USERS_PATH = config.BASE_DIR / "users.json"
PBKDF2_ITERATIONS = 200_000


def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    salt = bytes.fromhex(salt_hex)
    expected = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS).hex()
    return hmac.compare_digest(expected, digest_hex)


def _default_users() -> dict:
    """
    Seeded demo accounts. THESE ARE PUBLIC DEFAULT CREDENTIALS, printed to
    the console on first run -- change them before any real demo, and
    definitely before anything resembling real deployment. This file is NOT
    a substitute for real identity/access management.
    """
    return {
        "officer1": {
            "password_hash": _hash_password("officer123"), "role": "officer",
            "display_name": "Officer on Duty", "must_change_password": True,
        },
        "commander": {
            "password_hash": _hash_password("commander123"), "role": "commander",
            "display_name": "Sector Commander", "must_change_password": True,
        },
    }


def load_users() -> dict:
    if not USERS_PATH.exists():
        users = _default_users()
        save_users(users)
        print("=" * 70)
        print("CHAKRAVYUH: created default accounts in users.json")
        print("  officer1 / officer123   (role: officer)")
        print("  commander / commander123 (role: commander)")
        print("CHANGE THESE before any real demo or deployment.")
        print("=" * 70)
        return users
    return json.loads(USERS_PATH.read_text())


def save_users(users: dict) -> None:
    USERS_PATH.write_text(json.dumps(users, indent=2))


@dataclass
class Session:
    token: str
    username: str
    role: str
    display_name: str
    must_change_password: bool = False
    created_at: float = field(default_factory=time.time)


class AuthManager:
    def __init__(self):
        self.users = load_users()
        self.sessions: dict[str, Session] = {}

    def authenticate(self, username: str, password: str) -> Optional[Session]:
        user = self.users.get(username)
        if not user or not _verify_password(password, user["password_hash"]):
            return None
        token = secrets.token_urlsafe(32)
        session = Session(
            token=token, username=username, role=user["role"], display_name=user["display_name"],
            must_change_password=bool(user.get("must_change_password", False)),
        )
        self.sessions[token] = session
        return session

    def get_session(self, token: Optional[str]) -> Optional[Session]:
        if not token:
            return None
        return self.sessions.get(token)

    def logout(self, token: str) -> None:
        self.sessions.pop(token, None)

    def change_password(self, username: str, old_password: str, new_password: str) -> tuple[bool, str]:
        """
        Requires the CURRENT password to be verified first -- a session cookie
        alone is not enough to change the password, since a hijacked session
        shouldn't be able to lock the real user out. Returns (ok, error_message).
        """
        user = self.users.get(username)
        if not user:
            return False, "unknown user"
        if not _verify_password(old_password, user["password_hash"]):
            return False, "current password is incorrect"
        if len(new_password) < 8:
            return False, "new password must be at least 8 characters"
        if new_password == old_password:
            return False, "new password must differ from the current one"
        user["password_hash"] = _hash_password(new_password)
        user["must_change_password"] = False
        save_users(self.users)
        # Any existing sessions for this user were issued under the old
        # password; force re-login everywhere rather than leaving a stale
        # session whose must_change_password flag no longer matches reality.
        for tok in [t for t, s in self.sessions.items() if s.username == username]:
            self.sessions.pop(tok, None)
        return True, ""


# --- software/config tamper integrity check -------------------------------

def _hash_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class IntegrityEvent:
    timestamp: float
    file: str
    kind: str          # "config_changed_via_api" | "file_tampered_on_disk"
    detail: str


class IntegrityMonitor:
    """
    Watches config.py (and optionally other critical files) for on-disk
    changes that did NOT go through the /api/config endpoint, i.e. someone
    (or something) editing the running system's files directly.
    """

    WATCHED_FILES = ["config.py", "app.py", "modules/threat_assessment.py"]

    def __init__(self):
        self._hashes: dict[str, Optional[str]] = {
            f: _hash_file(config.BASE_DIR / f) for f in self.WATCHED_FILES
        }
        self.events: list[IntegrityEvent] = []

    def check(self) -> list[IntegrityEvent]:
        new_events = []
        for f in self.WATCHED_FILES:
            current = _hash_file(config.BASE_DIR / f)
            if current != self._hashes.get(f):
                event = IntegrityEvent(
                    timestamp=time.time(),
                    file=f,
                    kind="file_tampered_on_disk",
                    detail=f"{f} changed on disk outside the API -- integrity hash mismatch.",
                )
                self.events.append(event)
                new_events.append(event)
                self._hashes[f] = current
        return new_events

    def record_api_config_change(self, username: str, changes: dict) -> IntegrityEvent:
        event = IntegrityEvent(
            timestamp=time.time(),
            file="config (live, via API)",
            kind="config_changed_via_api",
            detail=f"{username} changed live settings: {changes}",
        )
        self.events.append(event)
        return event
