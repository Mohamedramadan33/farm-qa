# -*- coding: utf-8 -*-
"""
team_store.py — Team authentication, review states, and remote sync (Airtable / KoboToolbox).
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import datetime
from typing import Dict, Any, Optional, List
import requests

import farm_db
from work_divider import TEAM, TEAM_KEYS, DEFAULT_PASSWORD, display_name

_DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".data")


def _resolve_data_dir() -> str:
    try:
        os.makedirs(_DEFAULT_DATA_DIR, exist_ok=True)
        probe = os.path.join(_DEFAULT_DATA_DIR, ".write_test")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        return _DEFAULT_DATA_DIR
    except Exception:
        fallback = os.path.join(tempfile.gettempdir(), "ebda_farm_qa_data")
        os.makedirs(fallback, exist_ok=True)
        return fallback


DATA_DIR = _resolve_data_dir()
REVIEWS_FILE = os.path.join(DATA_DIR, "reviews.json")
USERS_FILE = os.path.join(DATA_DIR, "users.json")
ASSIGNMENTS_FILE = os.path.join(DATA_DIR, "assignments.json")
BOOTSTRAP_FILE = os.path.join(DATA_DIR, "first_login_passwords.json")

MIN_PASSWORD_LENGTH = 8

# scrypt cost parameters (OWASP-ish baseline for interactive logins).
_SCRYPT_N = 2 ** 14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 128 * 1024 * 1024


def hash_password(password: str) -> str:
    """Return a self-describing scrypt hash with a fresh random salt."""
    if not isinstance(password, str) or not password:
        raise ValueError("password must be a non-empty string")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )
    return "scrypt${}${}${}${}${}".format(
        _SCRYPT_N,
        _SCRYPT_R,
        _SCRYPT_P,
        base64.b64encode(salt).decode("ascii"),
        base64.b64encode(dk).decode("ascii"),
    )


def is_password_hash(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("scrypt$")


def _parse_password_hash(stored: Any):
    if not is_password_hash(stored):
        return None
    try:
        algo, n, r, p, salt_b64, dk_b64 = stored.split("$")
        if algo != "scrypt":
            return None
        return int(n), int(r), int(p), base64.b64decode(salt_b64), base64.b64decode(dk_b64)
    except Exception:
        return None


def verify_password_hash(stored: Any, password: Any) -> bool:
    """Constant-time check of a password against a stored scrypt hash."""
    parsed = _parse_password_hash(stored)
    if not parsed or not isinstance(password, str) or not password:
        return False
    n, r, p, salt, expected = parsed
    try:
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
            maxmem=_SCRYPT_MAXMEM,
        )
    except Exception:
        return False
    return hmac.compare_digest(dk, expected)


def _write_bootstrap_passwords(data: Dict[str, str]):
    try:
        _ensure_dir()
        tmp = BOOTSTRAP_FILE + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, BOOTSTRAP_FILE)
    except Exception as e:
        print(f"Warning: could not write {BOOTSTRAP_FILE}: {e}")


def _record_bootstrap_password(user_key: str, password: str):
    """Keep the one-time password next to the data dir (0600) so a missed console line is recoverable."""
    data = _load_json(BOOTSTRAP_FILE, {})
    if not isinstance(data, dict):
        data = {}
    data[user_key] = password
    _write_bootstrap_passwords(data)


def _clear_bootstrap_password(user_key: str):
    try:
        if not os.path.exists(BOOTSTRAP_FILE):
            return
        data = _load_json(BOOTSTRAP_FILE, {})
        if not isinstance(data, dict) or user_key not in data:
            return
        data.pop(user_key)
        if data:
            _write_bootstrap_passwords(data)
        else:
            os.remove(BOOTSTRAP_FILE)
    except Exception:
        pass


def _new_first_login_password(user_key: str) -> str:
    """Random per-user first-login password; never the shared '000000'."""
    password = secrets.token_urlsafe(9)
    print("=" * 68)
    print(f" Farm QA: generated a first-login password for '{user_key}': {password}")
    print(" Sign in with it once; the app then forces you to choose your own.")
    print(f" (also saved to {BOOTSTRAP_FILE} until the password is changed)")
    print("=" * 68)
    _record_bootstrap_password(user_key, password)
    return password


def _ensure_dir():
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
    except Exception:
        pass


def _load_json(path: str, default: Any) -> Any:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if data is not None else default
        except Exception:
            return default
    return default


def _db():
    """One short-lived SQLite handle per call (Streamlit runs in threads)."""
    return farm_db.connect(DATA_DIR, password_hasher=hash_password)


def _admin_keys() -> List[str]:
    raw = os.environ.get("FARM_QA_ADMINS", "mohamed")
    return [k.strip().lower() for k in raw.split(",") if k.strip()]


def is_admin(user_key: str) -> bool:
    """Admins see every farm. Configure with FARM_QA_ADMINS (comma separated)."""
    return (user_key or "").lower().strip() in _admin_keys()


def _upsert_user(conn, key: str, password_hash: str, must_change: bool,
                 name: Optional[str] = None, email: Optional[str] = None):
    stamp = farm_db.now_iso()
    row = conn.execute("SELECT user_key FROM users WHERE user_key = ?", (key,)).fetchone()
    admin_flag = 1 if is_admin(key) else 0
    if row is None:
        conn.execute(
            "INSERT INTO users(user_key, password_hash, must_change_password, name, email, "
            "is_admin, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (key, password_hash, 1 if must_change else 0, name, email, admin_flag, stamp, stamp),
        )
    else:
        conn.execute(
            "UPDATE users SET password_hash = ?, must_change_password = ?, "
            "name = COALESCE(?, name), email = COALESCE(?, email), is_admin = ?, updated_at = ? "
            "WHERE user_key = ?",
            (password_hash, 1 if must_change else 0, name, email, admin_flag, stamp, key),
        )


def get_users_db() -> Dict[str, Dict[str, Any]]:
    """Users keyed by team key. Passwords are only ever stored as scrypt hashes.

    Legacy JSON users (including plaintext passwords) are imported into SQLite
    on first open; accounts that do not exist yet get a random per-user
    first-login password with must_change_password set.
    """
    conn = _db()
    try:
        for k in TEAM_KEYS:
            row = conn.execute("SELECT * FROM users WHERE user_key = ?", (k,)).fetchone()
            if row is None or not is_password_hash(row["password_hash"]):
                _upsert_user(
                    conn,
                    k,
                    hash_password(_new_first_login_password(k)),
                    must_change=True,
                    name=TEAM[k]["name"],
                    email=TEAM[k]["email"],
                )
            elif not row["name"] or not row["email"]:
                conn.execute(
                    "UPDATE users SET name = COALESCE(name, ?), email = COALESCE(email, ?) "
                    "WHERE user_key = ?",
                    (TEAM[k]["name"], TEAM[k]["email"], k),
                )
        conn.commit()
        rows = conn.execute("SELECT * FROM users").fetchall()
    finally:
        conn.close()
    return {
        r["user_key"]: {
            "password_hash": r["password_hash"],
            "must_change_password": bool(r["must_change_password"]),
            "name": r["name"] or "",
            "email": r["email"] or "",
            "is_admin": bool(r["is_admin"]),
        }
        for r in rows
    }


def verify_user(user_key: str, password: str) -> Optional[Dict[str, Any]]:
    key = (user_key or "").lower().strip()
    if not key or not isinstance(password, str) or not password:
        return None
    get_users_db()  # ensures the row exists and legacy hashes are migrated
    conn = _db()
    try:
        row = conn.execute("SELECT * FROM users WHERE user_key = ?", (key,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    if not verify_password_hash(row["password_hash"], password):
        return None
    team = TEAM.get(key, {})
    return {
        "key": key,
        "name": row["name"] or team.get("name") or key,
        "email": row["email"] or team.get("email") or "",
        "must_change_password": bool(row["must_change_password"]),
        "is_admin": bool(row["is_admin"]) or is_admin(key),
    }


def update_password(user_key: str, new_password: str) -> bool:
    key = (user_key or "").lower().strip()
    if not isinstance(new_password, str) or len(new_password) < MIN_PASSWORD_LENGTH:
        return False
    if new_password == DEFAULT_PASSWORD:
        # the old shared default is never an acceptable password
        return False
    get_users_db()
    conn = _db()
    try:
        cur = conn.execute(
            "UPDATE users SET password_hash = ?, must_change_password = 0, updated_at = ? "
            "WHERE user_key = ?",
            (hash_password(new_password), farm_db.now_iso(), key),
        )
        conn.commit()
        ok = cur.rowcount > 0
    finally:
        conn.close()
    if ok:
        _clear_bootstrap_password(key)
    return ok


def get_all_reviews() -> Dict[str, Any]:
    conn = _db()
    try:
        master: Dict[str, Any] = {}
        for r in conn.execute("SELECT farm_id, payload FROM reviews"):
            try:
                master[r["farm_id"]] = json.loads(r["payload"])
            except Exception:
                continue
        fields: Dict[str, Any] = {}
        for r in conn.execute("SELECT farm_id, payload FROM field_decisions"):
            try:
                fields[r["farm_id"]] = json.loads(r["payload"])
            except Exception:
                continue
        photos: Dict[str, Any] = {}
        for r in conn.execute("SELECT farm_id, payload FROM photo_decisions"):
            try:
                photos[r["farm_id"]] = json.loads(r["payload"])
            except Exception:
                continue
    finally:
        conn.close()
    return {"master": master, "fields": fields, "photos": photos}


def save_master_review(farm_id: str, submission_id: str, record: Dict[str, Any]):
    record["farm_id"] = str(farm_id)
    record["submission_id"] = str(submission_id)
    record["Reviewed_At"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    conn = _db()
    try:
        conn.execute(
            "INSERT INTO reviews(farm_id, submission_id, payload, reviewed_at, updated_at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(farm_id) DO UPDATE SET "
            "submission_id = excluded.submission_id, payload = excluded.payload, "
            "reviewed_at = excluded.reviewed_at, updated_at = excluded.updated_at",
            (
                str(farm_id),
                str(submission_id),
                json.dumps(record, ensure_ascii=False),
                record["Reviewed_At"],
                farm_db.now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def save_field_decisions(farm_id: str, field_rows: List[Dict[str, Any]]):
    filtered = [
        f for f in field_rows
        if f.get("Field_Key", "").startswith("_AI_")
        or f.get("Item_Decision") != "OK"
        or f.get("Suggested_Correction_or_Comment", "").strip() != ""
        or f.get("Attach_to_Summary")
    ]
    conn = _db()
    try:
        conn.execute(
            "INSERT INTO field_decisions(farm_id, payload, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(farm_id) DO UPDATE SET payload = excluded.payload, "
            "updated_at = excluded.updated_at",
            (str(farm_id), json.dumps(filtered, ensure_ascii=False), farm_db.now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def save_photo_decision(farm_id: str, photo_key: str, decision: str, comment: str):
    fid = str(farm_id)
    conn = _db()
    try:
        row = conn.execute(
            "SELECT payload FROM photo_decisions WHERE farm_id = ?", (fid,)
        ).fetchone()
        decisions: Dict[str, Any] = {}
        if row is not None:
            try:
                decisions = json.loads(row["payload"]) or {}
            except Exception:
                decisions = {}
        decisions[photo_key] = {
            "decision": decision,
            "comment": comment,
            "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        conn.execute(
            "INSERT INTO photo_decisions(farm_id, payload, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(farm_id) DO UPDATE SET payload = excluded.payload, "
            "updated_at = excluded.updated_at",
            (fid, json.dumps(decisions, ensure_ascii=False), farm_db.now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def get_photo_decisions(farm_id: str) -> Dict[str, Any]:
    conn = _db()
    try:
        row = conn.execute(
            "SELECT payload FROM photo_decisions WHERE farm_id = ?", (str(farm_id),)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return {}
    try:
        return json.loads(row["payload"]) or {}
    except Exception:
        return {}


def get_assignments() -> Dict[str, Dict[str, Any]]:
    conn = _db()
    try:
        rows = conn.execute("SELECT submission_id, payload FROM assignments").fetchall()
    finally:
        conn.close()
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        try:
            out[r["submission_id"]] = json.loads(r["payload"])
        except Exception:
            continue
    return out


def save_assignments(assignments: Dict[str, Dict[str, Any]]):
    """Replace the assignment table with this mapping (the caller passes all of it)."""
    conn = _db()
    try:
        keep = [str(k) for k in assignments.keys()]
        if keep:
            placeholders = ",".join("?" for _ in keep)
            conn.execute(
                f"DELETE FROM assignments WHERE submission_id NOT IN ({placeholders})", keep
            )
        else:
            conn.execute("DELETE FROM assignments")
        for sub_id, rec in assignments.items():
            if not isinstance(rec, dict):
                continue
            conn.execute(
                "INSERT INTO assignments(submission_id, user_key, farm_id, assigned_by, "
                "assigned_at, payload) VALUES(?,?,?,?,?,?) ON CONFLICT(submission_id) DO UPDATE SET "
                "user_key = excluded.user_key, farm_id = excluded.farm_id, "
                "assigned_by = excluded.assigned_by, assigned_at = excluded.assigned_at, "
                "payload = excluded.payload",
                (
                    str(sub_id),
                    str(rec.get("to") or ""),
                    str(rec.get("farm_id") or ""),
                    str(rec.get("by") or ""),
                    str(rec.get("at") or ""),
                    json.dumps(rec, ensure_ascii=False),
                ),
            )
        conn.commit()
    finally:
        conn.close()


def set_assignment(sub_id: str, to_member: str, by_user: str = "manual", farm_id: str = ""):
    rec = {
        "to": to_member,
        "by": by_user,
        "at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "farm_id": str(farm_id),
    }
    conn = _db()
    try:
        conn.execute(
            "INSERT INTO assignments(submission_id, user_key, farm_id, assigned_by, "
            "assigned_at, payload) VALUES(?,?,?,?,?,?) ON CONFLICT(submission_id) DO UPDATE SET "
            "user_key = excluded.user_key, farm_id = excluded.farm_id, "
            "assigned_by = excluded.assigned_by, assigned_at = excluded.assigned_at, "
            "payload = excluded.payload",
            (str(sub_id), to_member, str(farm_id), by_user, rec["at"],
             json.dumps(rec, ensure_ascii=False)),
        )
        conn.commit()
    finally:
        conn.close()


def sync_to_kobo_validation(
    server_url: str,
    asset_uid: str,
    token: str,
    submission_id: str,
    status_code: str
) -> Dict[str, Any]:
    """
    PATCH validation status in KoboToolbox API
    status_code: 'validation_status_approved', 'validation_status_not_approved', 'validation_status_on_hold'
    """
    if not token or not asset_uid:
        return {"ok": False, "error": "Kobo Token or Asset UID is missing"}

    clean_server = server_url.rstrip("/")
    url = f"{clean_server}/api/v2/assets/{asset_uid}/data/validation_statuses/"
    headers = {
        "Authorization": f"Token {token}",
        "Content-Type": "application/json",
    }
    try:
        sub_id_int = int(submission_id)
        sub_val = sub_id_int
    except Exception:
        sub_val = submission_id

    payload = {
        "payload": {
            "submission_ids": [sub_val],
            "validation_status.uid": status_code,
        }
    }
    try:
        resp = requests.patch(url, headers=headers, json=payload, timeout=20)
        return {"ok": resp.status_code in [200, 201, 204], "status": resp.status_code}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def sync_to_airtable(
    api_key: str,
    base_id: str,
    table_name: str,
    review_record: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Upsert review record into Airtable using farm_id as merge key
    """
    if not api_key or not base_id or not table_name:
        return {
            "ok": True,
            "message": "تم حفظ المراجعة محلياً بنجاح (لم يتم تفعيل مفاتيح Airtable في الإعدادات)."
        }

    url = f"https://api.airtable.com/v0/{base_id}/{table_name}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    fields = {
        "farm_id": str(review_record.get("farm_id", "")),
        "submission_id": str(review_record.get("submission_id", "")),
        "Form_Status": str(review_record.get("Form_Status", "")),
        "Rejected_Items_Count": int(review_record.get("Rejected_Items_Count", 0)),
        "Consolidated_Comments": str(review_record.get("Consolidated_Comments", "")),
        "General_Auditor_Note": str(review_record.get("General_Auditor_Note", "")),
        "Auditor_Name": str(review_record.get("Auditor_Name", "")),
        "Reviewed_At": str(review_record.get("Reviewed_At", "")),
    }

    body = {
        "performUpsert": {"fieldsToMergeOn": ["farm_id"]},
        "typecast": True,
        "records": [{"fields": fields}],
    }
    try:
        resp = requests.patch(url, headers=headers, json=body, timeout=20)
        if resp.ok:
            return {"ok": True, "message": "تمت المزامنة بنجاح مع Airtable (Upsert)."}
        return {"ok": False, "message": f"رفض Airtable الطلب (كود {resp.status_code}): {resp.text[:250]}"}
    except Exception as e:
        return {"ok": False, "message": f"خطأ في الاتصال بـ Airtable: {e}"}


def fetch_kobo_submissions(server_url: str, asset_uid: str, token: str) -> List[Dict[str, Any]]:
    """
    Fetches live submissions from KoboToolbox API
    """
    if not token or not asset_uid:
        return []
    clean_server = server_url.rstrip("/")
    url = f"{clean_server}/api/v2/assets/{asset_uid}/data.json?limit=3000"
    headers = {"Authorization": f"Token {token}"}
    rows: List[Dict[str, Any]] = []

    try:
        while url:
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code == 401:
                print("Invalid or expired Kobo Token (401)")
                break
            if not resp.ok:
                print(f"Kobo API error {resp.status_code}")
                break
            data = resp.json()
            results = data.get("results", [])
            if isinstance(results, list):
                rows.extend(results)
            url = data.get("next")
    except Exception as e:
        print(f"Error fetching Kobo: {e}")
    return rows


def fetch_kobo_asset_schema(server_url: str, asset_uid: str, token: str) -> Dict[str, str]:
    """
    Fetches the KoboToolbox asset survey questions to map question/field keys directly
    to the human Arabic titles defined in the form.
    """
    if not token or not asset_uid:
        return {}
    clean_server = server_url.rstrip("/")
    url = f"{clean_server}/api/v2/assets/{asset_uid}.json"
    headers = {"Authorization": f"Token {token}"}
    labels_map: Dict[str, str] = {}
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        if resp.ok:
            data = resp.json()
            survey = data.get("content", {}).get("survey", [])
            for q in survey:
                name = q.get("name") or q.get("$autoname")
                label_val = q.get("label")
                if not name or not label_val:
                    continue
                clean_lbl = ""
                if isinstance(label_val, str):
                    clean_lbl = label_val.strip()
                elif isinstance(label_val, list) and label_val:
                    clean_lbl = str(label_val[0]).strip()
                elif isinstance(label_val, dict):
                    clean_lbl = (
                        label_val.get("Arabic (ar)")
                        or label_val.get("Arabic")
                        or label_val.get("ar")
                        or list(label_val.values())[0]
                    )
                    clean_lbl = str(clean_lbl).strip() if clean_lbl else ""
                if clean_lbl:
                    labels_map[name] = clean_lbl
                    labels_map[name.split("/")[-1]] = clean_lbl
    except Exception as e:
        print(f"Error fetching Kobo asset schema: {e}")
    return labels_map


def fetch_airtable_reviews(api_key: str, base_id: str, table_name: str) -> Dict[str, Any]:
    """
    Fetches all master review records from Airtable
    """
    if not api_key or not base_id or not table_name:
        return {}
    url = f"https://api.airtable.com/v0/{base_id}/{table_name}"
    headers = {"Authorization": f"Bearer {api_key}"}
    reviews: Dict[str, Any] = {}

    try:
        offset = None
        while True:
            params = {}
            if offset:
                params["offset"] = offset
            resp = requests.get(url, headers=headers, params=params, timeout=6)
            if not resp.ok:
                break
            data = resp.json()
            for rec in data.get("records", []):
                fields = rec.get("fields", {})
                fid = str(fields.get("farm_id", "")).strip()
                if fid:
                    reviews[fid] = {
                        "farm_id": fid,
                        "submission_id": str(fields.get("submission_id", "")),
                        "Form_Status": str(fields.get("Form_Status", "Pending Review")),
                        "Rejected_Items_Count": int(fields.get("Rejected_Items_Count", 0) or 0),
                        "Consolidated_Comments": str(fields.get("Consolidated_Comments", "")),
                        "General_Auditor_Note": str(fields.get("General_Auditor_Note", "")),
                        "Auditor_Name": str(fields.get("Auditor_Name", "")),
                        "Reviewed_At": str(fields.get("Reviewed_At", "")),
                    }
            offset = data.get("offset")
            if not offset:
                break
    except Exception as e:
        print(f"Error fetching Airtable: {e}")
    return reviews

