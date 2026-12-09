# -*- coding: utf-8 -*-
"""Tests for team_store password hashing, legacy migration and first-login rules."""

import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import farm_db
import team_store as store
import work_divider as wd


class PasswordHashingTests(unittest.TestCase):
    def test_hash_roundtrip_and_format(self):
        h = store.hash_password("correct horse battery")
        self.assertTrue(h.startswith("scrypt$"))
        self.assertEqual(len(h.split("$")), 6)
        self.assertTrue(store.verify_password_hash(h, "correct horse battery"))
        self.assertFalse(store.verify_password_hash(h, "correct horse batterY"))
        self.assertFalse(store.verify_password_hash(h, ""))
        self.assertFalse(store.verify_password_hash(None, "x"))

    def test_salt_is_per_password(self):
        a = store.hash_password("same-password")
        b = store.hash_password("same-password")
        self.assertNotEqual(a, b)
        self.assertTrue(store.verify_password_hash(a, "same-password"))
        self.assertTrue(store.verify_password_hash(b, "same-password"))

    def test_plaintext_is_never_a_valid_hash(self):
        self.assertFalse(store.verify_password_hash("000000", "000000"))
        self.assertFalse(store.is_password_hash("000000"))


class UserStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="farmqa-auth-")
        self._saved = (store.DATA_DIR, store.USERS_FILE, store.BOOTSTRAP_FILE)
        store.DATA_DIR = self.tmp
        store.USERS_FILE = os.path.join(self.tmp, "users.json")
        store.BOOTSTRAP_FILE = os.path.join(self.tmp, "first_login_passwords.json")
        self.user = wd.TEAM_KEYS[0]

    def tearDown(self):
        store.DATA_DIR, store.USERS_FILE, store.BOOTSTRAP_FILE = self._saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _db_users(self):
        conn = farm_db.connect(self.tmp)
        try:
            return {r["user_key"]: dict(r) for r in conn.execute("SELECT * FROM users")}
        finally:
            conn.close()

    def _bootstrap(self):
        with open(store.BOOTSTRAP_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_shared_default_password_is_rejected(self):
        self.assertIsNone(store.verify_user(self.user, "000000"))

    def test_first_login_uses_generated_password_and_forces_change(self):
        db = store.get_users_db()
        self.assertIn(self.user, db)
        self.assertNotIn("password", db[self.user])
        self.assertTrue(store.is_password_hash(db[self.user]["password_hash"]))
        self.assertTrue(db[self.user]["must_change_password"])

        first_login = self._bootstrap()[self.user]
        self.assertNotEqual(first_login, "000000")
        self.assertGreaterEqual(len(first_login), 10)

        verified = store.verify_user(self.user, first_login)
        self.assertIsNotNone(verified)
        self.assertTrue(verified["must_change_password"])
        self.assertIsNone(store.verify_user(self.user, first_login + "x"))

    def test_plaintext_legacy_record_is_migrated(self):
        os.makedirs(self.tmp, exist_ok=True)
        with open(store.USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(
                {
                    self.user: {
                        "password": "legacy-secret",
                        "must_change_password": False,
                        "name": "Legacy Name",
                        "email": "legacy@example.com",
                    }
                },
                f,
            )

        verified = store.verify_user(self.user, "legacy-secret")
        self.assertIsNotNone(verified)
        self.assertTrue(verified["must_change_password"])
        self.assertEqual(verified["name"], "Legacy Name")

        row = self._db_users()[self.user]
        self.assertTrue(store.is_password_hash(row["password_hash"]))
        self.assertTrue(store.verify_password_hash(row["password_hash"], "legacy-secret"))
        self.assertEqual(row["must_change_password"], 1)

        # the plaintext must not be left behind on disk
        with open(store.USERS_FILE, "r", encoding="utf-8") as f:
            on_disk = json.load(f)
        self.assertNotIn("password", on_disk[self.user])

    def test_update_password_rules(self):
        store.get_users_db()
        first_login = self._bootstrap()[self.user]

        self.assertFalse(store.update_password(self.user, "short"))
        self.assertFalse(store.update_password(self.user, "000000"))
        self.assertFalse(store.update_password("nobody", "a-long-enough-password"))

        self.assertTrue(store.update_password(self.user, "my-own-password-1"))
        self.assertIsNone(store.verify_user(self.user, first_login))
        verified = store.verify_user(self.user, "my-own-password-1")
        self.assertIsNotNone(verified)
        self.assertFalse(verified["must_change_password"])

        row = self._db_users()[self.user]
        self.assertTrue(store.is_password_hash(row["password_hash"]))
        self.assertEqual(row["must_change_password"], 0)
        if os.path.exists(store.BOOTSTRAP_FILE):
            self.assertNotIn(self.user, self._bootstrap())

    def test_admin_flag_follows_configuration(self):
        db = store.get_users_db()
        self.assertTrue(db["mohamed"]["is_admin"])
        self.assertFalse(db["mansy"]["is_admin"])
        self.assertTrue(store.is_admin("Mohamed"))
        self.assertFalse(store.is_admin("mansy"))


if __name__ == "__main__":
    unittest.main()
