# -*- coding: utf-8 -*-
"""Tests for the SQLite store behind reviews, assignments and users."""

import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import farm_db
import team_store as store


class SqliteStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="farmqa-db-")
        self._saved = (store.DATA_DIR, store.USERS_FILE)
        store.DATA_DIR = self.tmp
        store.USERS_FILE = os.path.join(self.tmp, "users.json")

    def tearDown(self):
        store.DATA_DIR, store.USERS_FILE = self._saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_database_file_is_created_under_data_dir(self):
        store.get_assignments()
        self.assertTrue(os.path.exists(farm_db.db_path(self.tmp)))

    def test_master_review_roundtrip_and_overwrite(self):
        store.save_master_review("F-1", "sub-1", {"Decision": "OK", "Note": "first"})
        reviews = store.get_all_reviews()
        self.assertEqual(reviews["master"]["F-1"]["Decision"], "OK")
        self.assertEqual(reviews["master"]["F-1"]["submission_id"], "sub-1")
        self.assertIn("Reviewed_At", reviews["master"]["F-1"])

        store.save_master_review("F-1", "sub-1", {"Decision": "REJECT"})
        reviews = store.get_all_reviews()
        self.assertEqual(reviews["master"]["F-1"]["Decision"], "REJECT")
        self.assertEqual(len(reviews["master"]), 1)

    def test_field_decisions_keep_only_flagged_rows(self):
        rows = [
            {"Field_Key": "farm_name", "Item_Decision": "OK",
             "Suggested_Correction_or_Comment": "", "Attach_to_Summary": False},
            {"Field_Key": "area", "Item_Decision": "WRONG",
             "Suggested_Correction_or_Comment": "should be 2", "Attach_to_Summary": False},
            {"Field_Key": "_AI_canopy", "Item_Decision": "OK",
             "Suggested_Correction_or_Comment": "", "Attach_to_Summary": False},
        ]
        store.save_field_decisions("F-2", rows)
        saved = store.get_all_reviews()["fields"]["F-2"]
        keys = sorted(r["Field_Key"] for r in saved)
        self.assertEqual(keys, ["_AI_canopy", "area"])

    def test_photo_decisions_merge_per_farm(self):
        store.save_photo_decision("F-3", "photo1.jpg", "accept", "")
        store.save_photo_decision("F-3", "photo2.jpg", "reject", "blurry")
        decisions = store.get_photo_decisions("F-3")
        self.assertEqual(decisions["photo1.jpg"]["decision"], "accept")
        self.assertEqual(decisions["photo2.jpg"]["comment"], "blurry")
        self.assertEqual(store.get_photo_decisions("F-999"), {})

    def test_assignments_set_and_replace(self):
        store.set_assignment("sub-1", "mansy", by_user="auto", farm_id="F-1")
        store.set_assignment("sub-2", "haidy", by_user="auto", farm_id="F-2")
        assigns = store.get_assignments()
        self.assertEqual(assigns["sub-1"]["to"], "mansy")
        self.assertEqual(assigns["sub-2"]["farm_id"], "F-2")

        store.save_assignments({"sub-1": assigns["sub-1"]})
        assigns = store.get_assignments()
        self.assertIn("sub-1", assigns)
        self.assertNotIn("sub-2", assigns)

    def test_legacy_json_files_are_imported_once(self):
        with open(os.path.join(self.tmp, "reviews.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "master": {"F-7": {"farm_id": "F-7", "submission_id": "s-7", "Decision": "OK"}},
                    "fields": {"F-7": [{"Field_Key": "area", "Item_Decision": "WRONG"}]},
                    "photos": {"F-7": {"a.jpg": {"decision": "accept", "comment": ""}}},
                },
                f,
            )
        with open(os.path.join(self.tmp, "assignments.json"), "w", encoding="utf-8") as f:
            json.dump({"s-7": {"to": "islam", "by": "auto", "at": "2026-01-01 10:00", "farm_id": "F-7"}}, f)

        reviews = store.get_all_reviews()
        self.assertEqual(reviews["master"]["F-7"]["Decision"], "OK")
        self.assertEqual(reviews["fields"]["F-7"][0]["Field_Key"], "area")
        self.assertEqual(reviews["photos"]["F-7"]["a.jpg"]["decision"], "accept")
        self.assertEqual(store.get_assignments()["s-7"]["to"], "islam")

        # a second connect must not duplicate or overwrite what is now in SQLite
        store.save_master_review("F-7", "s-7", {"Decision": "REJECT"})
        conn = farm_db.connect(self.tmp)
        try:
            conn.close()
        finally:
            pass
        self.assertEqual(store.get_all_reviews()["master"]["F-7"]["Decision"], "REJECT")


if __name__ == "__main__":
    unittest.main()
