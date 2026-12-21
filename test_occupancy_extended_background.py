import unittest

import numpy as np
import pandas as pd

from compare_occupancy_extended_background import CHANNELS, CLOCK, build_design, build_specifications, channel_columns, daily_partition, forecast_day
import test_occupancy_classifier_families as classifier_tests
from train_experiment_models import METRICS


def readings():
    pieces = []
    for day in range(5):
        times = pd.date_range(pd.Timestamp("2026-11-01T08:00:00Z") + pd.Timedelta(days=day), periods=960, freq="30s")
        frame = pd.DataFrame({"timestamp_utc": times, "ID": 36, "PM1": 1 + np.arange(960) / 1000, "PM4": 2.0})
        for number, metric in enumerate(METRICS):
            frame[metric] = 20 + number * 3 + day / 10 + np.arange(960) / 1000 + np.sin(np.arange(960) / 70) / 10
        pieces.append(frame)
    return pd.concat(pieces, ignore_index=True)


class OccupancyExtendedBackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = readings()
        cls.design, cls.predictors, _, _ = build_design(cls.raw)

    def test_exact_seven_fixed_conditions_and_feature_counts(self):
        source = classifier_tests.OccupancyClassifierFamilyTests()
        source.setUp()
        specs = build_specifications(source.specifications)
        self.assertEqual(len(specs), 7)
        self.assertEqual([spec["feature_count"] for spec in specs.values()], [7, 8, 8, 37, 42, 42, 2])
        self.assertEqual(specs["clock_only"]["columns"], CLOCK)
        for representation in ["pm1", "pm1_thermal"]:
            base = specs[f"{representation}__base"]["columns"]
            for mode in ["background", "persistence"]:
                spec = specs[f"{representation}__{mode}"]
                self.assertEqual(spec["columns"][:len(base)], base)
                self.assertEqual(len(spec["columns"]) - len(base), 1 if representation == "pm1" else 5)

    def test_origins_no_future_or_cross_day_and_approximately_twenty_minute_readiness(self):
        self.assertTrue(self.design.origin_utc.le(self.design.timestamp_utc - pd.Timedelta(minutes=5)).all())
        self.assertTrue(self.design.origin_utc.dt.date.eq(self.design.timestamp_utc.dt.date).all())
        self.assertEqual(self.design.timestamp_utc.iloc[0], self.raw.timestamp_utc.iloc[40])
        self.assertTrue(self.design.origin_age_minutes.between(5, 5.75).all())

    def test_channel_isolation_and_no_weekday_or_labels(self):
        for metric in CHANNELS:
            self.assertEqual(len(self.predictors[metric]), 11)
            for name in self.predictors[metric]:
                self.assertTrue(name in [*CLOCK, "origin_age_minutes", f"origin__{metric}"] or name in [f"origin__{column}" for column in channel_columns(metric)])
            self.assertFalse(any(token in name for name in self.predictors[metric] for token in ["label", "SEQ", "weekday", "weekend", "evidence"]))

    def test_future_prefix_invariance_and_gap_reset(self):
        cutoff = pd.Timestamp("2026-11-05T10:00:00Z")
        prefix, _, _, _ = build_design(self.raw[self.raw.timestamp_utc.le(cutoff)])
        pd.testing.assert_frame_equal(prefix, self.design[self.design.timestamp_utc.le(cutoff)].reset_index(drop=True))
        changed = self.raw.copy()
        boundary = pd.Timestamp("2026-11-05T11:00:00Z")
        changed.loc[changed.timestamp_utc.ge(boundary), "timestamp_utc"] += pd.Timedelta(minutes=3)
        result, _, _, _ = build_design(changed)
        restart = boundary + pd.Timedelta(minutes=3)
        self.assertFalse(result.timestamp_utc.between(restart, restart + pd.Timedelta(minutes=20), inclusive="left").any())

    def test_insufficient_prior_data_has_no_fallback(self):
        result, audit = forecast_day(self.design, self.predictors, "2026-11-02", set())
        self.assertTrue(result.empty)
        self.assertEqual(audit[0]["status"], "insufficient_prior_history_no_fallback")

    def test_training_is_strictly_prior_and_excludes_whole_outer_days(self):
        training, prediction, audit = daily_partition(self.design, "2026-11-05", {"2026-11-02", "2026-11-05"})
        self.assertEqual(audit["status"], "eligible")
        self.assertFalse(set(training.day) & {"2026-11-02", "2026-11-05"})
        self.assertTrue(training.timestamp_utc.lt(pd.Timestamp("2026-11-05T00:00:00Z")).all())
        self.assertFalse(training.timestamp_utc.dt.floor("5min").duplicated().any())
        self.assertTrue(prediction.day.eq("2026-11-05").all())

    def test_excluded_day_changes_cannot_change_training_forecasts(self):
        excluded = {"2026-11-02", "2026-11-05"}
        first, audit = forecast_day(self.design, self.predictors, "2026-11-05", excluded)
        changed = self.raw.copy()
        changed.loc[changed.timestamp_utc.dt.strftime("%Y-%m-%d").eq("2026-11-02"), CHANNELS] += 3
        design, predictors, _, _ = build_design(changed)
        second, second_audit = forecast_day(design, predictors, "2026-11-05", excluded)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(audit, second_audit)

    def test_no_self_fitting_or_future_input_effect(self):
        first, audit = forecast_day(self.design, self.predictors, "2026-11-05", set())
        changed = self.raw.copy()
        cutoff = pd.Timestamp("2026-11-05T10:00:00Z")
        changed.loc[changed.timestamp_utc.gt(cutoff), CHANNELS] += 3
        design, predictors, _, _ = build_design(changed)
        second, second_audit = forecast_day(design, predictors, "2026-11-05", set())
        pd.testing.assert_frame_equal(first[first.timestamp_utc.le(cutoff)], second[second.timestamp_utc.le(cutoff)])
        self.assertEqual(audit, second_audit)

    def test_thermal_changes_cannot_change_pm1_forecast(self):
        first, _ = forecast_day(self.design, self.predictors, "2026-11-05", set())
        changed = self.raw.copy()
        changed[["BME_T", "SEN_T", "BME_H", "SEN_H"]] += 2
        design, predictors, _, _ = build_design(changed)
        second, _ = forecast_day(design, predictors, "2026-11-05", set())
        np.testing.assert_array_equal(first["expected__PM1"], second["expected__PM1"])

    def test_errors_are_measured_minus_forecast_and_simple_change(self):
        result, audits = forecast_day(self.design, self.predictors, "2026-11-05", set())
        self.assertEqual(len(audits), 5)
        for metric in CHANNELS:
            np.testing.assert_allclose(result[f"background_error__{metric}"], result[f"actual__{metric}"] - result[f"expected__{metric}"])
            np.testing.assert_allclose(result[f"persistence_error__{metric}"], result[f"actual__{metric}"] - result[f"origin__{metric}"])


if __name__ == "__main__":
    unittest.main()
