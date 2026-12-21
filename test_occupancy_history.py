import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from compare_occupancy_history import EXTENDED, REFERENCE, build_histories, ensure_new_destination, feature_sets, predict_fold
from train_experiment_models import METRICS


def readings():
    frame = pd.DataFrame({"timestamp_utc": pd.date_range("2026-11-01T10:00Z", periods=100, freq="30s"),
                          "ID": 36, "PM1": 1.0, "PM4": 1.0, **{metric: np.linspace(1, 3, 100) for metric in METRICS}})
    frame[["BME_T", "SEN_T"]] = 20.0
    frame[["BME_H", "SEN_H"]] = 50.0
    return frame


def reference_columns():
    columns = [f"{metric}__minus_mean_{minutes}min" for metric in METRICS for minutes in [1, 5]]
    return columns + ["SEN_minus_BME_T", "SEN_minus_BME_H"] + [f"{metric}__std_5min" for metric in METRICS]


class OccupancyHistoryTests(unittest.TestCase):
    def test_feature_whitelist_retains_reference(self):
        specifications = feature_sets(reference_columns())
        self.assertEqual(len(specifications[REFERENCE]), 26)
        self.assertEqual(len(specifications[EXTENDED]), 58)
        self.assertEqual(specifications[EXTENDED][:26], specifications[REFERENCE])
        self.assertEqual(len(set(specifications[EXTENDED])), 58)
        self.assertFalse(any(token in column.lower() for column in specifications[EXTENDED]
                             for token in ["label", "interval", "clock", "weekday", "seq", "pressure", "background"]))

    def test_exact_trailing_values_and_readiness(self):
        raw = readings()
        built, invalid = build_histories(raw)
        self.assertEqual(invalid, 0)
        self.assertFalse(built.history_ready_15min.iloc[29])
        self.assertTrue(built.history_ready_15min.iloc[30])
        for minutes in [1, 5, 10, 15]:
            tail = raw[(raw.timestamp_utc > raw.timestamp_utc.iloc[40] - pd.Timedelta(minutes=minutes)) & (raw.timestamp_utc <= raw.timestamp_utc.iloc[40])].VOC
            self.assertAlmostEqual(built.loc[40, f"VOC__minus_mean_{minutes}min"], raw.VOC.iloc[40] - tail.mean())
            if minutes != 1:
                self.assertAlmostEqual(built.loc[40, f"VOC__std_{minutes}min"], tail.std())

    def test_future_perturbation_and_prefix_invariance(self):
        raw = readings()
        first, _ = build_histories(raw)
        changed = raw.copy()
        changed.loc[61:, "VOC"] += 1000
        second, _ = build_histories(changed)
        pd.testing.assert_frame_equal(first.iloc[:61], second.iloc[:61])
        prefix, _ = build_histories(raw.iloc[:61])
        pd.testing.assert_frame_equal(first.iloc[:61], prefix)

    def test_gap_and_invalid_reading_reset_history(self):
        raw = readings()
        raw.loc[40:, "timestamp_utc"] += pd.Timedelta(minutes=2)
        built, _ = build_histories(raw)
        self.assertFalse(built.history_ready_15min.iloc[40])
        self.assertFalse(built.history_ready_15min.iloc[69])
        self.assertTrue(built.history_ready_15min.iloc[70])
        raw = readings()
        raw.loc[40, "BME_T"] = np.nan
        built, invalid = build_histories(raw)
        self.assertEqual(invalid, 1)
        after = built[built.timestamp_utc >= raw.timestamp_utc.iloc[41]]
        self.assertFalse(after.history_ready_15min.iloc[0])
        self.assertTrue(after.history_ready_15min.iloc[30])

    def test_utc_midnight_reset(self):
        raw = readings()
        raw.timestamp_utc = pd.date_range("2026-11-01T23:40Z", periods=100, freq="30s")
        built, _ = build_histories(raw)
        after = built[built.timestamp_utc >= pd.Timestamp("2026-11-02T00:00Z")]
        self.assertFalse(after.history_ready_15min.iloc[0])
        self.assertTrue(after.history_ready_15min.iloc[30])

    def test_invalid_packets_ids_and_duplicate_timestamps(self):
        raw = readings()
        with self.assertRaises(ValueError):
            build_histories(pd.concat([raw, raw.iloc[:1]], ignore_index=True))
        with self.assertRaises(ValueError):
            build_histories(raw.assign(ID=20))
        raw.loc[40, ["PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx", "SEN_T", "SEN_H"]] = 0
        built, invalid = build_histories(raw)
        self.assertEqual(invalid, 1)
        self.assertFalse(built[built.timestamp_utc.eq(raw.timestamp_utc.iloc[41])].history_ready_15min.iloc[0])

    def test_training_day_overlap_and_single_class_rejected(self):
        frame = pd.DataFrame({"day": ["2026-11-01"] * 4, "label": [0, 1, 0, 1], "value": [0, 1, 2, 3]})
        with self.assertRaises(ValueError):
            predict_fold(frame, frame, ["value"])
        with self.assertRaises(ValueError):
            predict_fold(frame[frame.label.eq(0)], frame.assign(day="2026-11-02"), ["value"])

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "run"
            ensure_new_destination(destination)
            destination.mkdir()
            with self.assertRaises(FileExistsError):
                ensure_new_destination(destination)


if __name__ == "__main__":
    unittest.main()
