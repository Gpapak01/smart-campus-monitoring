import io
import unittest

import numpy as np
import pandas as pd

from compare_occupancy_history import EXTENDED, REFERENCE, feature_sets
from compare_occupancy_sensor_groups import GROUPS, build_specifications, inner_day_folds, select_candidate
from test_occupancy_history import reference_columns
from train_experiment_models import METRICS


class OccupancySensorGroupTests(unittest.TestCase):
    def setUp(self):
        self.features = feature_sets(reference_columns())
        self.specifications = build_specifications(self.features)

    def test_exact_scope_and_unchanged_controls(self):
        self.assertEqual(len(self.specifications), 18)
        self.assertEqual(set(metric for group in GROUPS.values() for metric in group), set(METRICS))
        self.assertEqual(self.specifications["5min__all"]["columns"], self.features[REFERENCE])
        self.assertEqual(self.specifications["15min__all"]["columns"], self.features[EXTENDED])

    def test_removed_groups_and_contrasts_do_not_leak(self):
        for history in ["5min", "15min"]:
            for group, metrics in GROUPS.items():
                removed = self.specifications[f"{history}__without_{group}"]["columns"]
                self.assertFalse(any(column.split("__")[0] in metrics for column in removed))
                if group == "temperature":
                    self.assertNotIn("SEN_minus_BME_T", removed)
                if group == "humidity":
                    self.assertNotIn("SEN_minus_BME_H", removed)
                alone = self.specifications[f"{history}__only_{group}"]["columns"]
                for column in alone:
                    self.assertTrue(column.split("__")[0] in metrics or
                                    column == "SEN_minus_BME_T" and group == "temperature" or
                                    column == "SEN_minus_BME_H" and group == "humidity")

    def test_expected_feature_counts(self):
        for history, count in [("5min", 3), ("15min", 7)]:
            self.assertEqual(self.specifications[f"{history}__only_gas"]["feature_count"], count * 2)
            self.assertEqual(self.specifications[f"{history}__only_particles"]["feature_count"], count * 2)
            self.assertEqual(self.specifications[f"{history}__only_temperature"]["feature_count"], count * 2 + 1)
            self.assertEqual(self.specifications[f"{history}__only_humidity"]["feature_count"], count * 2 + 1)

    def test_inner_dates_cover_training_only_with_both_states(self):
        rows = []
        for number in range(10):
            for label in ([0, 1] if number < 4 else [1]):
                rows.append({"day": f"2026-11-{number + 1:02d}", "label": label})
        training = pd.DataFrame(rows)
        folds = inner_day_folds(training)
        self.assertEqual(sorted(day for fold in folds for day in fold), sorted(training.day.unique()))
        self.assertNotIn("2026-12-01", [day for fold in folds for day in fold])
        for fold in folds:
            self.assertEqual(training[training.day.isin(fold)].label.nunique(), 2)
            self.assertEqual(training[~training.day.isin(fold)].label.nunique(), 2)

    def test_insufficient_empty_dates_rejected(self):
        with self.assertRaises(ValueError):
            inner_day_folds(pd.DataFrame({"day": ["2026-11-01", "2026-11-02", "2026-11-03"], "label": [0, 0, 1]}))

    def test_selection_uses_inner_scores_and_fewer_features_tie(self):
        scores = pd.DataFrame([{"candidate": candidate, "inner_fold": fold, "balanced_accuracy": 0.6}
                               for candidate in self.specifications for fold in range(3)])
        selected, ranked = select_candidate(scores, self.specifications)
        self.assertEqual(selected, "5min__only_gas")
        scores.loc[scores.candidate.eq("15min__without_temperature"), "balanced_accuracy"] = 0.7
        selected, ranked = select_candidate(scores, self.specifications)
        self.assertEqual(selected, "15min__without_temperature")
        self.assertAlmostEqual(ranked.mean_inner_balanced_accuracy.iloc[0], 0.7)

    def test_missing_and_nonfinite_inner_scores_rejected(self):
        scores = pd.DataFrame([{"candidate": candidate, "inner_fold": fold, "balanced_accuracy": 0.6}
                               for candidate in self.specifications for fold in range(3)])
        with self.assertRaises(ValueError):
            select_candidate(scores.iloc[:-1], self.specifications)
        scores.loc[0, "balanced_accuracy"] = np.nan
        with self.assertRaises(ValueError):
            select_candidate(scores, self.specifications)

    def test_float_csv_round_trip_preserves_low_variance_features(self):
        values = pd.DataFrame({"value": [0.00000012345678901234567, 0.00000012345678901234568, 0.12345678901234567]})
        restored = pd.read_csv(io.StringIO(values.to_csv(index=False)), float_precision="round_trip")
        np.testing.assert_array_equal(values.value, restored.value)


if __name__ == "__main__":
    unittest.main()
