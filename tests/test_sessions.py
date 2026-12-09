# -*- coding: utf-8 -*-
"""Tests for server-side sessions (signature, expiry, revocation)."""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import farm_db
import sessions as session_store


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="farmqa-session-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_create_and_validate(self):
        token = session_store.create_session(self.tmp, "mansy")
        self.assertIn(".", token)
        self.assertEqual(session_store.validate_session(self.tmp, token), "mansy")
        self.assertTrue(os.path.exists(os.path.join(self.tmp, session_store.SECRET_FILENAME)))
        mode = os.stat(os.path.join(self.tmp, session_store.SECRET_FILENAME)).st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_tampered_or_unknown_token_is_rejected(self):
        token = session_store.create_session(self.tmp, "mansy")
        session_id, signature = token.split(".", 1)
        self.assertIsNone(session_store.validate_session(self.tmp, "nonsense"))
        self.assertIsNone(session_store.validate_session(self.tmp, ""))
        self.assertIsNone(session_store.validate_session(self.tmp, f"{session_id}.{'0' * 64}"))
        # a well-formed but unknown id fails even with a valid-looking signature
        self.assertIsNone(session_store.validate_session(self.tmp, f"unknown-id.{signature}"))

    def test_logout_revokes_immediately(self):
        token = session_store.create_session(self.tmp, "haidy")
        self.assertTrue(session_store.revoke_session(self.tmp, token))
        self.assertIsNone(session_store.validate_session(self.tmp, token))
        # revoking twice reports nothing left to do
        self.assertFalse(session_store.revoke_session(self.tmp, token))

    def test_expired_session_is_rejected_and_marked(self):
        token = session_store.create_session(self.tmp, "islam")
        session_id = token.split(".", 1)[0]
        expired_at = "2000-01-01 00:00:00"
        conn = farm_db.connect(self.tmp)
        try:
            conn.execute(
                "UPDATE sessions SET expires_at = ? WHERE session_id = ?",
                (expired_at, session_id),
            )
            conn.commit()
        finally:
            conn.close()
        # re-sign with the real server secret so the failure is expiry, not the MAC
        secret = session_store._load_secret(self.tmp)
        expired_token = f"{session_id}.{session_store._sign(secret, session_id, 'islam', expired_at)}"
        self.assertIsNone(session_store.validate_session(self.tmp, expired_token))
        conn = farm_db.connect(self.tmp)
        try:
            row = conn.execute(
                "SELECT revoked FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        finally:
            conn.close()
        self.assertEqual(row["revoked"], 1)

    def test_changed_expiry_breaks_the_signature(self):
        token = session_store.create_session(self.tmp, "islam")
        session_id = token.split(".", 1)[0]
        conn = farm_db.connect(self.tmp)
        try:
            conn.execute(
                "UPDATE sessions SET expires_at = '2999-01-01 00:00:00' WHERE session_id = ?",
                (session_id,),
            )
            conn.commit()
        finally:
            conn.close()
        self.assertIsNone(session_store.validate_session(self.tmp, token))

    def test_revoke_all_sessions_for_a_user(self):
        a = session_store.create_session(self.tmp, "mohamed")
        b = session_store.create_session(self.tmp, "mohamed")
        other = session_store.create_session(self.tmp, "mansy")
        self.assertEqual(session_store.revoke_user_sessions(self.tmp, "mohamed"), 2)
        self.assertIsNone(session_store.validate_session(self.tmp, a))
        self.assertIsNone(session_store.validate_session(self.tmp, b))
        self.assertEqual(session_store.validate_session(self.tmp, other), "mansy")

    def test_token_from_another_install_does_not_validate(self):
        other_dir = tempfile.mkdtemp(prefix="farmqa-other-")
        try:
            foreign = session_store.create_session(other_dir, "mansy")
            session_id, signature = foreign.split(".", 1)
            # replay the id and signature into this install
            conn = farm_db.connect(self.tmp)
            try:
                conn.execute(
                    "INSERT INTO sessions(session_id, user_key, created_at, expires_at, last_seen, revoked) "
                    "VALUES(?,?,?,?,?,0)",
                    (session_id, "mansy", farm_db.now_iso(), "2999-01-01 00:00:00", farm_db.now_iso()),
                )
                conn.commit()
            finally:
                conn.close()
            self.assertIsNone(session_store.validate_session(self.tmp, foreign))
        finally:
            shutil.rmtree(other_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
