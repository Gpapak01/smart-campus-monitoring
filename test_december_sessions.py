import unittest
from datetime import datetime, timedelta, timezone

from evaluate_december_sessions import Reading, first_matches, recalls, replay, select_rows


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(seconds):
    return START + timedelta(seconds=seconds)


def packet(source, issued):
    return {
        "source_timestamp_utc": at(source).isoformat(),
        "issued_at_utc": at(issued).isoformat(),
        "delivery_kind": "live",
        "rows": [{"key": "door_E", "state": "Closed"}],
    }


class DecemberTests(unittest.TestCase):
    def test_latest_update_is_selected_before_label_filtering(self):
        blocks = [(at(0), at(60), "Open", "Occupied")]
        readings, updates = select_rows([packet(30, 65), packet(60, 65)], blocks)
        self.assertEqual(len(readings), 1)
        self.assertEqual(updates, [])

    def test_timeliness_and_single_state(self):
        blocks = [(at(0), at(120), "Open", "Occupied")]
        readings, updates = select_rows([packet(0, 90), packet(30, 121)], blocks)
        self.assertEqual(len(updates), 1)
        self.assertEqual(recalls(readings, ["Occupied"], "occupancy"), {"Occupied": 100})

    def test_conflicting_predictions_must_be_consecutive_and_recent(self):
        rows = [Reading(at(seconds), at(seconds), "Closed", "Empty", {"door_E": label})
                for seconds, label in [(0, "Closed"), (30, "Open"), (125, "Open"), (155, "Open")]]
        self.assertEqual(replay(rows, "door_E", 2), ["Closed", "Closed", "Closed", "Open"])
        self.assertEqual(replay(rows, "door_E", 3), ["Closed"] * 4)

    def test_issue_time_is_not_the_label_time(self):
        blocks = [(at(0), at(60), "Open", "Empty"), (at(60), at(120), "Closed", "Empty")]
        readings, updates = select_rows([packet(50, 77)], blocks)
        self.assertEqual(readings[0].door, "Open")
        matches = list(first_matches(blocks, updates, ["Closed"]))
        self.assertEqual(matches, [("Closed", at(60), readings[0])])
        self.assertLess(readings[0].source, at(60))
