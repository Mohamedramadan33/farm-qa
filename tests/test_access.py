# -*- coding: utf-8 -*-
"""Tests for reviewer access control."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import access_control as ac
import work_divider as wd


def farm(sid, farm_id):
    return {"_id": sid, "farm_id": farm_id, "farm_name": f"farm {farm_id}"}


FARMS = [farm("s1", "F-1"), farm("s2", "F-2"), farm("s3", "F-3"), farm("s4", "F-4")]
TEAM = wd.TEAM_KEYS  # mohamed, mansy, haidy, islam


class AccessControlTests(unittest.TestCase):
    def test_admin_sees_everything(self):
        visible, resolved, farm_ids = ac.visible_farms(
            FARMS, "mohamed", True, {}, {}, TEAM, wd.display_name
        )
        self.assertEqual([f["farm_id"] for f in visible], ["F-1", "F-2", "F-3", "F-4"])
        self.assertEqual(resolved["s1"], "mohamed")
        self.assertEqual(farm_ids["s4"], "F-4")

    def test_reviewer_sees_only_their_round_robin_farms(self):
        visible, resolved, _ = ac.visible_farms(
            FARMS, "mansy", False, {}, {}, TEAM, wd.display_name
        )
        self.assertEqual(resolved["s2"], "mansy")
        self.assertEqual([f["farm_id"] for f in visible], ["F-2"])

    def test_reviewer_keeps_a_farm_they_already_reviewed(self):
        # F-1 is round-robin owned by mohamed; haidy sees it only through her review
        reviews = {"F-1": {"Auditor_Key": "haidy", "Form_Status": "Approved Entire Form"}}
        visible, _, _ = ac.visible_farms(FARMS, "haidy", False, {}, reviews, TEAM, wd.display_name)
        self.assertIn("F-1", [f["farm_id"] for f in visible])

        # a legacy record that only carries the display name still counts
        legacy = {"F-1": {"Auditor_Name": "Haidy"}}
        visible, _, _ = ac.visible_farms(FARMS, "haidy", False, {}, legacy, TEAM, wd.display_name)
        self.assertIn("F-1", [f["farm_id"] for f in visible])

        # someone else's review does not unlock it
        other = {"F-1": {"Auditor_Key": "islam"}}
        visible, _, _ = ac.visible_farms(FARMS, "haidy", False, {}, other, TEAM, wd.display_name)
        self.assertNotIn("F-1", [f["farm_id"] for f in visible])

    def test_explicit_assignment_wins_and_positions_stay_stable(self):
        assignments = {"s1": {"to": "islam"}, "s2": {"to": "islam"}}
        visible, resolved, _ = ac.visible_farms(
            FARMS, "islam", False, assignments, {}, TEAM, wd.display_name
        )
        # s4 falls to islam by round robin in the full list, so it is theirs too
        self.assertEqual([f["farm_id"] for f in visible], ["F-1", "F-2", "F-4"])
        # unassigned farms keep the round-robin owner they had in the full list
        self.assertEqual(resolved["s3"], "haidy")
        self.assertEqual(resolved["s4"], "islam")

    def test_unknown_user_sees_nothing(self):
        visible, _, _ = ac.visible_farms(FARMS, "stranger", False, {}, {}, TEAM, wd.display_name)
        self.assertEqual(visible, [])

    def test_empty_team_list_does_not_crash(self):
        visible, resolved, _ = ac.visible_farms(FARMS, "mohamed", False, {}, {}, [], wd.display_name)
        self.assertEqual(visible, [])
        self.assertEqual(resolved, {})


if __name__ == "__main__":
    unittest.main()
