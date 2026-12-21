import unittest

import numpy as np
import pandas as pd

from compare_occupancy_history import build_histories, feature_sets
from compare_occupancy_particle_sets import PARTICLE_SETS, build_particle_history, build_specifications, select_candidate
from compare_occupancy_sensor_groups import build_specifications as group_specifications
from test_occupancy_history import readings, reference_columns


class OccupancyParticleTests(unittest.TestCase):
    def test_exact_fourteen_candidates_both_histories(self):
        specifications = build_specifications()
        self.assertEqual(len(specifications), 14)
        self.assertEqual(len(PARTICLE_SETS), 7)
        for spec in specifications.values():
            self.assertEqual(spec["feature_count"], len(spec["measurements"]) * (3 if spec["history"] == "5min" else 7))
            self.assertEqual(len(spec["columns"]), len(set(spec["columns"])))
            self.assertTrue(all(column.split("__")[0] in spec["measurements"] for column in spec["columns"]))

    def test_reference_feature_order_is_identical(self):
        specifications = build_specifications()
        previous = group_specifications(feature_sets(reference_columns()))
        for history in ["5min", "15min"]:
            self.assertEqual(specifications[f"{history}__pm25_pm10"]["columns"], previous[f"{history}__only_particles"]["columns"])

    def test_rebuilt_particle_matches_existing_feature_definition(self):
        raw = readings()
        base, _ = build_histories(raw)
        rebuilt = build_particle_history(raw, base, "PM2.5")
        columns = [column for column in rebuilt if column.startswith("PM2.5__") and "history" not in column and "ready" not in column]
        pd.testing.assert_frame_equal(rebuilt[columns], base[columns])
        raw.PM1 = np.linspace(0.5, 3.5, len(raw))
        rebuilt = build_particle_history(raw, base, "PM1")
        for minutes in [1, 5, 10, 15]:
            tail = raw[(raw.timestamp_utc > raw.timestamp_utc.iloc[40] - pd.Timedelta(minutes=minutes)) & (raw.timestamp_utc <= raw.timestamp_utc.iloc[40])].PM1
            self.assertAlmostEqual(rebuilt.loc[40, f"PM1__minus_mean_{minutes}min"], raw.PM1.iloc[40] - tail.mean())
            if minutes != 1:
                self.assertAlmostEqual(rebuilt.loc[40, f"PM1__std_{minutes}min"], tail.std())

    def test_future_and_prefix_invariance(self):
        raw = readings()
        base, _ = build_histories(raw)
        first = build_particle_history(raw, base, "PM1")
        changed = raw.copy()
        changed.loc[61:, "PM1"] += 1000
        changed_base, _ = build_histories(changed)
        second = build_particle_history(changed, changed_base, "PM1")
        pd.testing.assert_frame_equal(first.iloc[:61], second.iloc[:61])
        prefix_base, _ = build_histories(raw.iloc[:61])
        prefix = build_particle_history(raw.iloc[:61], prefix_base, "PM1")
        pd.testing.assert_frame_equal(first.iloc[:61], prefix)

    def test_additional_invalid_particle_resets_only_its_history(self):
        raw = readings()
        raw.loc[40, "PM1"] = np.nan
        base, _ = build_histories(raw)
        rebuilt = build_particle_history(raw, base, "PM1")
        self.assertFalse(rebuilt.timestamp_utc.eq(raw.timestamp_utc.iloc[40]).any())
        after = rebuilt[rebuilt.timestamp_utc >= raw.timestamp_utc.iloc[41]]
        self.assertFalse(after.PM1__ready_15min.iloc[0])
        self.assertFalse(after.PM1__ready_15min.iloc[29])
        self.assertTrue(after.PM1__ready_15min.iloc[30])
        self.assertTrue(base.history_ready_15min.iloc[41])

    def test_base_gap_midnight_and_invalid_reset_are_preserved(self):
        for mode in ["gap", "midnight", "invalid"]:
            raw = readings()
            if mode == "gap":
                raw.loc[40:, "timestamp_utc"] += pd.Timedelta(minutes=2)
            elif mode == "midnight":
                raw.timestamp_utc = pd.date_range("2026-11-01T23:40Z", periods=100, freq="30s")
            else:
                raw.loc[39, "BME_T"] = np.nan
            base, _ = build_histories(raw)
            rebuilt = build_particle_history(raw, base, "PM4")
            after = rebuilt[rebuilt.timestamp_utc >= raw.timestamp_utc.iloc[40]]
            self.assertFalse(after.PM4__ready_15min.iloc[0])
            self.assertTrue(after.PM4__ready_15min.iloc[30])

    def test_invalid_metric_duplicate_and_other_board_rejected(self):
        raw = readings()
        base, _ = build_histories(raw)
        for metric in ["VOC", "PRESS"]:
            with self.assertRaises(ValueError):
                build_particle_history(raw, base, metric)
        with self.assertRaises(ValueError):
            build_particle_history(pd.concat([raw, raw.iloc[:1]]), base, "PM1")
        with self.assertRaises(ValueError):
            build_particle_history(raw.assign(ID=20), base, "PM1")

    def test_training_side_selection_and_deterministic_tie(self):
        specifications = build_specifications()
        scores = pd.DataFrame([{"candidate": candidate, "inner_fold": fold, "balanced_accuracy": 0.6}
                               for candidate in specifications for fold in range(3)])
        selected, _ = select_candidate(scores, specifications)
        self.assertEqual(selected, "5min__pm1")
        scores.loc[scores.candidate.eq("15min__all_particles"), "balanced_accuracy"] = 0.7
        selected, _ = select_candidate(scores, specifications)
        self.assertEqual(selected, "15min__all_particles")
        with self.assertRaises(ValueError):
            select_candidate(scores.iloc[:-1], specifications)
        scores.loc[0, "balanced_accuracy"] = np.nan
        with self.assertRaises(ValueError):
            select_candidate(scores, specifications)


if __name__ == "__main__":
    unittest.main()
