# -*- coding: utf-8 -*-
"""farm_db.py — SQLite storage for the Python (Streamlit) path.

Users, sessions, reviews and assignments used to live in JSON files under
.data/. They now live in one SQLite database so that writes are atomic and a
half-written file cannot wipe a review. Standard library only (sqlite3).

One short-lived connection per call keeps Streamlit's per-session threads from
sharing a handle. WAL mode lets a read run while another session writes.
"""

import datetime
import json
import os
import sqlite3
from typing import Any, Callable, Dict, Optional

DB_FILENAME = "farm_qa_python.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_key TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    must_change_password INTEGER NOT NULL DEFAULT 1,
    name TEXT,
    email TEXT,
    is_admin INTEGER NOT NULL DEFAULT 0,
    created_at TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_key TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    last_seen TEXT,
    revoked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_key);

CREATE TABLE IF NOT EXISTS reviews (
    farm_id TEXT PRIMARY KEY,
    submission_id TEXT,
    payload TEXT NOT NULL,
    reviewed_at TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS field_decisions (
    farm_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS photo_decisions (
    farm_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS assignments (
    submission_id TEXT PRIMARY KEY,
    user_key TEXT,
    farm_id TEXT,
    assigned_by TEXT,
    assigned_at TEXT,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def now_iso() -> str:
    return datetime.datetime.now().replace(microsecond=0).isoformat(sep=" ")


def db_path(data_dir: str) -> str:
    return os.path.join(data_dir, DB_FILENAME)


def connect(data_dir: str, password_hasher: Optional[Callable[[str], str]] = None) -> sqlite3.Connection:
    """Open the database for this data dir, creating and migrating it if needed."""
    os.makedirs(data_dir, exist_ok=True)
    conn = sqlite3.connect(db_path(data_dir), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(SCHEMA)
        _migrate_json_files(conn, data_dir, password_hasher)
        conn.commit()
    except Exception:
        conn.close()
        raise
    return conn


def _get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _read_json_file(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if data is not None else default
    except Exception:
        return default


def _migrate_json_files(
    conn: sqlite3.Connection, data_dir: str, password_hasher: Optional[Callable[[str], str]]
) -> None:
    """Import the old JSON stores once, then leave them untouched on disk."""
    if _get_meta(conn, "json_imported_at"):
        return
    imported = False
    plaintext_found = False
    stamp = now_iso()

    # users.json: {"mohamed": {"password": "...", "must_change_password": false, ...}}
    users = _read_json_file(os.path.join(data_dir, "users.json"), {})
    if isinstance(users, dict) and users:
        for key, u in users.items():
            if not isinstance(u, dict):
                continue
            raw = u.get("password_hash")
            force_change = False
            if not isinstance(raw, str) or not raw.startswith("scrypt$"):
                plain = u.get("password")
                if isinstance(plain, str) and plain and password_hasher is not None:
                    raw = password_hasher(plain)
                    # a password that sat in plaintext on disk must be replaced
                    force_change = True
                    plaintext_found = True
                else:
                    continue
            conn.execute(
                "INSERT INTO users(user_key, password_hash, must_change_password, name, email, "
                "is_admin, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(user_key) DO NOTHING",
                (
                    str(key).lower().strip(),
                    raw,
                    1 if (force_change or u.get("must_change_password", True)) else 0,
                    u.get("name"),
                    u.get("email"),
                    1 if u.get("is_admin") else 0,
                    stamp,
                    stamp,
                ),
            )
            imported = True

    # reviews.json: {"master": {fid: rec}, "fields": {fid: [rows]}, "photos": {fid: {...}}}
    reviews = _read_json_file(os.path.join(data_dir, "reviews.json"), {})
    if isinstance(reviews, dict):
        for fid, rec in (reviews.get("master") or {}).items():
            if not isinstance(rec, dict):
                continue
            conn.execute(
                "INSERT INTO reviews(farm_id, submission_id, payload, reviewed_at, updated_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(farm_id) DO NOTHING",
                (
                    str(fid),
                    str(rec.get("submission_id") or ""),
                    json.dumps(rec, ensure_ascii=False),
                    rec.get("Reviewed_At"),
                    stamp,
                ),
            )
            imported = True
        for fid, rows in (reviews.get("fields") or {}).items():
            conn.execute(
                "INSERT INTO field_decisions(farm_id, payload, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(farm_id) DO NOTHING",
                (str(fid), json.dumps(rows, ensure_ascii=False), stamp),
            )
            imported = True
        for fid, decisions in (reviews.get("photos") or {}).items():
            conn.execute(
                "INSERT INTO photo_decisions(farm_id, payload, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(farm_id) DO NOTHING",
                (str(fid), json.dumps(decisions, ensure_ascii=False), stamp),
            )
            imported = True

    # assignments.json: {sub_id: {"to":..., "by":..., "at":..., "farm_id":...}}
    assigns = _read_json_file(os.path.join(data_dir, "assignments.json"), {})
    if isinstance(assigns, dict):
        for sub_id, rec in assigns.items():
            if not isinstance(rec, dict):
                continue
            conn.execute(
                "INSERT INTO assignments(submission_id, user_key, farm_id, assigned_by, "
                "assigned_at, payload) VALUES(?,?,?,?,?,?) ON CONFLICT(submission_id) DO NOTHING",
                (
                    str(sub_id),
                    str(rec.get("to") or ""),
                    str(rec.get("farm_id") or ""),
                    str(rec.get("by") or ""),
                    str(rec.get("at") or ""),
                    json.dumps(rec, ensure_ascii=False),
                ),
            )
            imported = True

    if plaintext_found:
        _scrub_plaintext_users_file(os.path.join(data_dir, "users.json"))

    if imported:
        _set_meta(conn, "json_imported_at", stamp)


def _scrub_plaintext_users_file(path: str) -> None:
    """Rewrite the old users.json without any plaintext password left on disk."""
    data = _read_json_file(path, {})
    if not isinstance(data, dict) or not data:
        return
    changed = False
    for key, u in data.items():
        if isinstance(u, dict) and "password" in u:
            u.pop("password", None)
            changed = True
    if not changed:
        return
    try:
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        pass
