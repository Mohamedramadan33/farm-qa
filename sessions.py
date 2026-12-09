# -*- coding: utf-8 -*-
"""sessions.py — server-side sessions for the Streamlit path.

A session is a random id plus an HMAC over (id, user, expiry), kept in the
sessions table. Nothing in the browser is trusted: every rerun re-checks the
signature against the server secret, then the row (exists, not revoked, not
expired). Logout revokes the row, so a copied token stops working at once.

Without a new dependency Streamlit cannot set an HttpOnly cookie, so the token
lives in server-side session state. Closing the browser therefore ends the
session: there is nothing stored in the browser to resume from.
"""

import base64
import datetime
import hashlib
import hmac
import os
import secrets
from typing import Optional

import farm_db

SECRET_FILENAME = "python_session_secret"
DEFAULT_HOURS = 12


def _session_hours() -> int:
    try:
        return max(1, int(os.environ.get("FARM_QA_SESSION_HOURS", DEFAULT_HOURS)))
    except Exception:
        return DEFAULT_HOURS


def _secret_path(data_dir: str) -> str:
    return os.path.join(data_dir, SECRET_FILENAME)


def _load_secret(data_dir: str) -> bytes:
    path = _secret_path(data_dir)
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read().strip()
        if data:
            return data
    secret = base64.urlsafe_b64encode(secrets.token_bytes(32))
    os.makedirs(data_dir, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(secret)
    return secret


def _sign(secret: bytes, session_id: str, user_key: str, expires_at: str) -> str:
    msg = f"{session_id}|{user_key}|{expires_at}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def _split(token: str):
    if not isinstance(token, str) or token.count(".") != 1:
        return None
    session_id, signature = token.split(".", 1)
    if not session_id or not signature:
        return None
    return session_id, signature


def create_session(data_dir: str, user_key: str) -> str:
    key = (user_key or "").lower().strip()
    session_id = secrets.token_urlsafe(32)
    expires_at = (
        datetime.datetime.now() + datetime.timedelta(hours=_session_hours())
    ).replace(microsecond=0).isoformat(sep=" ")
    conn = farm_db.connect(data_dir)
    try:
        conn.execute(
            "INSERT INTO sessions(session_id, user_key, created_at, expires_at, last_seen, revoked) "
            "VALUES(?,?,?,?,?,0)",
            (session_id, key, farm_db.now_iso(), expires_at, farm_db.now_iso()),
        )
        conn.commit()
    finally:
        conn.close()
    return f"{session_id}.{_sign(_load_secret(data_dir), session_id, key, expires_at)}"


def validate_session(data_dir: str, token: str) -> Optional[str]:
    """Return the user key for a live session, or None."""
    parts = _split(token)
    if not parts:
        return None
    session_id, signature = parts
    conn = farm_db.connect(data_dir)
    try:
        row = conn.execute(
            "SELECT session_id, user_key, expires_at, revoked FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None or row["revoked"]:
            return None
        expected = _sign(_load_secret(data_dir), session_id, row["user_key"], row["expires_at"])
        if not hmac.compare_digest(expected, signature):
            return None
        if str(row["expires_at"]) <= farm_db.now_iso():
            conn.execute("UPDATE sessions SET revoked = 1 WHERE session_id = ?", (session_id,))
            conn.commit()
            return None
        conn.execute(
            "UPDATE sessions SET last_seen = ? WHERE session_id = ?",
            (farm_db.now_iso(), session_id),
        )
        conn.commit()
        return row["user_key"]
    finally:
        conn.close()


def revoke_session(data_dir: str, token: str) -> bool:
    parts = _split(token)
    if not parts:
        return False
    session_id, _ = parts
    conn = farm_db.connect(data_dir)
    try:
        cur = conn.execute(
            "UPDATE sessions SET revoked = 1 WHERE session_id = ? AND revoked = 0", (session_id,)
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def revoke_user_sessions(data_dir: str, user_key: str) -> int:
    conn = farm_db.connect(data_dir)
    try:
        cur = conn.execute(
            "UPDATE sessions SET revoked = 1 WHERE user_key = ? AND revoked = 0",
            ((user_key or "").lower().strip(),),
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()
