import unittest

import numpy as np
import pandas as pd

from compare_door_particle_sets import build_particle_history
from compare_pressure_reassessment import add_pair, attach_pressure, context_features, paired_results
from pressure_reassessment_features import build_pressure_history, pressure_columns
from train_experiment_models import METRICS


def synthetic_readings():
    times = pd.date_range("2026-10-20T22:30:00Z", periods=150, freq="30s")
    readings = pd.DataFrame({"timestamp_utc": times, "ID": 36, "PRESS": 1000 + np.sin(np.arange(150) / 17)})
    for metric in [*METRICS, "PM1", "PM4"]:
        readings[metric] = 15.0
    return readings


class PressureHistoryTests(unittest.TestCase):
    def test_numeric_windows_and_lags(self):
        raw = synthetic_readings()
        result, audit = build_pressure_history(raw)
        stamp = raw.timestamp_utc.iloc[39]
        point = result.set_index("timestamp_utc").loc[stamp]
        values = raw.set_index("timestamp_utc").PRESS
        window = values.loc[(values.index > stamp - pd.Timedelta(minutes=5)) & (values.index <= stamp)]
        self.assertAlmostEqual(point.PRESS__mean_5min, window.mean(), places=10)
        self.assertAlmostEqual(point.PRESS__std_5min, window.std(ddof=1), places=10)
        self.assertAlmostEqual(point["long__PRESS__delta_15min"], values.loc[stamp] - values.loc[stamp - pd.Timedelta(minutes=15)], places=10)
        self.assertEqual(audit["bad_pressure_raw_rows"], 0)

    def test_reproduces_existing_door_builder(self):
        raw = synthetic_readings()
        own, _ = build_pressure_history(raw)
        prior, _ = build_particle_history(raw, "PRESS")
        rebuilt = own.set_index("timestamp_utc").loc[prior.index, prior.columns]
        pd.testing.assert_frame_equal(rebuilt, prior)

    def test_future_changes_do_not_change_past(self):
        raw = synthetic_readings()
        before, _ = build_pressure_history(raw)
        raw.loc[80:, "PRESS"] += 20
        after, _ = build_pressure_history(raw)
        pd.testing.assert_frame_equal(before.iloc[:80], after.iloc[:80])

    def test_midnight_gap_and_invalid_reset(self):
        for kind in ["midnight", "gap", "invalid"]:
            raw = synthetic_readings()
            if kind == "gap":
                raw.loc[40:, "timestamp_utc"] += pd.Timedelta(minutes=2)
                anchor = raw.timestamp_utc.iloc[40]
            elif kind == "invalid":
                raw.loc[39, "PRESS"] = np.nan
                anchor = raw.timestamp_utc.iloc[40]
            else:
                anchor = pd.Timestamp("2026-10-21T00:00:00Z")
                raw.timestamp_utc += pd.Timedelta(hours=1)
            result, _ = build_pressure_history(raw)
            point = result.set_index("timestamp_utc").loc[anchor]
            self.assertFalse(point.pressure_ready_5min)
            self.assertFalse(point.pressure_ready_15min)
            self.assertTrue(pd.isna(point.PRESS__std_5min))

    def test_pressure_guard(self):
        raw = synthetic_readings()
        raw.loc[40:43, "PRESS"] = [0, 1200, np.inf, np.nan]
        result, audit = build_pressure_history(raw)
        self.assertEqual(audit["bad_pressure_raw_rows"], 4)
        self.assertFalse(result.timestamp_utc.isin(raw.timestamp_utc.iloc[40:44]).any())

    def test_nullable_missing_other_sensor_resets_history(self):
        raw = synthetic_readings()
        raw[METRICS] = raw[METRICS].astype("Float64")
        raw.loc[39, "BME_T"] = pd.NA
        result, audit = build_pressure_history(raw)
        self.assertEqual(audit["invalid_raw_rows"], 1)
        point = result.set_index("timestamp_utc").loc[raw.timestamp_utc.iloc[40]]
        self.assertFalse(point.pressure_ready_5min)
        self.assertTrue(pd.isna(point.PRESS__std_5min))

    def test_feature_counts_and_absolute_control(self):
        self.assertEqual(len(pressure_columns("5min")), 3)
        self.assertEqual(len(pressure_columns("15min")), 7)
        self.assertEqual(len(pressure_columns("15min", True)), 8)
        self.assertNotIn("PRESS__current", pressure_columns("15min"))

    def test_constant_offset_changes_levels_not_centered_features(self):
        raw = synthetic_readings()
        first, _ = build_pressure_history(raw)
        raw.PRESS += 5
        second, _ = build_pressure_history(raw)
        np.testing.assert_allclose(first[pressure_columns("15min")], second[pressure_columns("15min")], atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(second.PRESS__current - first.PRESS__current, 5)

    def test_missing_pressure_never_silently_excludes_rows(self):
        raw = synthetic_readings()
        pressure, _ = build_pressure_history(raw)
        with self.assertRaises(ValueError):
            attach_pressure(raw[["timestamp_utc"]], pressure, pressure_columns("15min"))

    def test_context_is_explicit_and_unique(self):
        timestamp = pd.Timestamp("2026-10-20T12:00Z")
        frame = pd.DataFrame({"timestamp_utc": [timestamp]})
        forecasts = pd.DataFrame({"timestamp_utc": [timestamp, timestamp], "context": ["outer0", "final"],
                                  "background_error__VOC": [1.0, 99.0]})
        self.assertEqual(context_features(frame, forecasts, "outer0").background_error__VOC.iloc[0], 1)

    def test_pair_keeps_original_columns(self):
        specs = {}
        add_pair(specs, "gas", ["VOC", "NOx"], ["PRESS"])
        self.assertEqual(specs["gas__plus_pressure"]["columns"], ["VOC", "NOx", "PRESS"])
        self.assertEqual(specs["gas__plus_pressure"]["reference"], "gas")

    def test_paired_corrections_are_state_specific(self):
        rows = pd.DataFrame({"timestamp_utc": pd.date_range("2026-10-20T12:00Z", periods=4, freq="30s"),
            "day": "2026-10-20", "fold": 0, "scenario": "original", "label": [0, 0, 1, 1]})
        old = rows.assign(candidate="base", prediction=[1, 0, 1, 1])
        new = rows.assign(candidate="pressure", prediction=[0, 0, 0, 1])
        reports = paired_results(pd.concat([old, new]), {"base": {"reference": None}, "pressure": {"reference": "base"}}, "occupancy")
        all_rows = reports["pressure_corrections"].query("state == 'all'").iloc[0]
        self.assertEqual(all_rows.corrected_errors, 1)
        self.assertEqual(all_rows.introduced_errors, 1)


if __name__ == "__main__":
    unittest.main()
