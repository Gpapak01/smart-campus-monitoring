import unittest

import numpy as np
import pandas as pd

from compare_occupancy_history import feature_sets
from compare_occupancy_particle_additions import ADDITIONS, FOUNDATIONS, build_specifications, merge_frozen_features, select_candidate
from compare_occupancy_particle_sets import build_specifications as particle_specifications
from test_occupancy_history import reference_columns


class OccupancyParticleAdditionTests(unittest.TestCase):
    def setUp(self):
        self.particles = particle_specifications()
        self.specifications = build_specifications(self.particles, feature_sets(reference_columns()))

    def test_exact_twelve_fixed_candidates_and_three_foundations(self):
        self.assertEqual(len(self.specifications), 12)
        self.assertEqual(set(ADDITIONS), {"none", "gas", "temperature", "humidity"})
        self.assertNotIn("5min__pm1", self.specifications)
        for foundation in FOUNDATIONS:
            self.assertEqual(self.specifications[foundation]["columns"], self.particles[foundation]["columns"])
            self.assertEqual(sum(spec["foundation"] == foundation for spec in self.specifications.values()), 4)

    def test_only_one_added_group_and_exact_foundation_prefix(self):
        for spec in self.specifications.values():
            reference = self.particles[spec["foundation"]]
            self.assertEqual(spec["columns"][:reference["feature_count"]], reference["columns"])
            self.assertEqual(set(spec["measurements"]), set(reference["measurements"]) | set(ADDITIONS[spec["addition"]]))
            for column in spec["columns"]:
                self.assertTrue(column.split("__")[0] in spec["measurements"] or
                                column == "SEN_minus_BME_T" and spec["addition"] == "temperature" or
                                column == "SEN_minus_BME_H" and spec["addition"] == "humidity")

    def test_expected_counts_and_no_duplicate_features(self):
        for name, spec in self.specifications.items():
            extra = 0 if spec["addition"] == "none" else (6 if spec["history"] == "5min" else 14)
            extra += int(spec["addition"] in {"temperature", "humidity"})
            self.assertEqual(spec["feature_count"], self.particles[spec["foundation"]]["feature_count"] + extra, name)
            self.assertEqual(len(spec["columns"]), len(set(spec["columns"])))

    def test_contrasts_do_not_leak_between_groups(self):
        for spec in self.specifications.values():
            self.assertEqual("SEN_minus_BME_T" in spec["columns"], spec["addition"] == "temperature")
            self.assertEqual("SEN_minus_BME_H" in spec["columns"], spec["addition"] == "humidity")

    def test_no_forbidden_predictors(self):
        for spec in self.specifications.values():
            for column in spec["columns"]:
                self.assertFalse(any(token in column.lower() for token in
                                     ["label", "seq", "interval", "clock", "weekday", "background", "pressure", "batt"]))

    def test_inner_selection_scope_ranking_and_tie(self):
        scores = pd.DataFrame([{"candidate": candidate, "inner_fold": fold, "balanced_accuracy": 0.6}
                               for candidate in self.specifications for fold in range(3)])
        selected, _ = select_candidate(scores, self.specifications)
        self.assertEqual(selected, "5min__pm25_pm10")
        scores.loc[scores.candidate.eq("15min__pm1__plus_humidity"), "balanced_accuracy"] = 0.7
        selected, _ = select_candidate(scores, self.specifications)
        self.assertEqual(selected, "15min__pm1__plus_humidity")

    def test_missing_duplicate_nonfinite_or_extra_scores_rejected(self):
        scores = pd.DataFrame([{"candidate": candidate, "inner_fold": fold, "balanced_accuracy": 0.6}
                               for candidate in self.specifications for fold in range(3)])
        for invalid in [scores.iloc[:-1], pd.concat([scores, scores.iloc[:1]]), scores.assign(balanced_accuracy=np.nan),
                        pd.concat([scores, pd.DataFrame([{"candidate": "not_approved", "inner_fold": 0, "balanced_accuracy": 0.9}])])]:
            with self.assertRaises(ValueError):
                select_candidate(invalid, self.specifications)

    def frames(self):
        history = pd.DataFrame({"timestamp_utc": pd.date_range("2026-11-01T10:00Z", periods=7510, freq="30s"),
            "SEQ": np.arange(7510), "day": "2026-11-01", "label": 1, "interval": "known", "evidence": "original",
            "door_context": "closed", "PM2.5__std_5min": np.arange(7510) / 1000, "VOC__std_5min": 1.0})
        particles = history.drop(columns="VOC__std_5min").assign(PM1__std_5min=2.0)
        return history, particles

    def test_merge_preserves_metadata_values_and_order(self):
        history, particles = self.frames()
        merged = merge_frozen_features(history, particles.iloc[::-1])
        pd.testing.assert_frame_equal(merged[history.columns], history)
        self.assertTrue(merged.PM1__std_5min.eq(2.0).all())
        self.assertEqual(len(merged.columns), len(history.columns) + 1)

    def test_merge_rejects_changed_label_value_duplicate_and_missing(self):
        history, particles = self.frames()
        changed_label = particles.copy()
        changed_label.loc[0, "label"] = 0
        changed_value = particles.copy()
        changed_value.loc[0, "PM2.5__std_5min"] += 0.1
        for invalid in [changed_label, changed_value, particles.iloc[:-1], pd.concat([particles.iloc[:-1], particles.iloc[:1]])]:
            with self.assertRaises((ValueError, AssertionError)):
                merge_frozen_features(history, invalid)


if __name__ == "__main__":
    unittest.main()
