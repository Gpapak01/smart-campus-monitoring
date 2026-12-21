import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compare_door_joint_thermal import CONTROLS, TARGET, build_specifications, fit_fixed, validate_metadata
from compare_door_sensor_selection import build_long_history, train_predict
from compare_occupancy_history import ensure_new_destination
from train_experiment_models import METRICS


def readings():
    frame = pd.DataFrame({"timestamp_utc": pd.date_range("2026-10-17T10:00:00Z", periods=100, freq="30s")})
    for position, metric in enumerate(METRICS):
        frame[metric] = 20 + position + np.sin(np.arange(100) / 9)
    frame["PM1"], frame["PM4"] = 1.0, 2.0
    return frame


class DoorJointThermalTests(unittest.TestCase):
    def setUp(self):
        self.raw = readings()
        self.history, columns, _ = build_long_history(self.raw)
        groups = {"gas_only": ["VOC", "NOx"], "gas_plus_temperature": ["VOC", "NOx", "BME_T", "SEN_T"],
            "gas_plus_humidity": ["VOC", "NOx", "BME_H", "SEN_H"], "gas_plus_particles": ["VOC", "NOx", "PM2.5", "PM10"],
            "all_measurements_long": METRICS}
        self.parent = {name: [column for metric in metrics for column in columns[metric]] for name, metrics in groups.items()}

    def test_one_new_joint_condition_and_five_unchanged_controls(self):
        specifications = build_specifications(self.parent)
        self.assertEqual(set(specifications), {*CONTROLS, TARGET})
        for name in CONTROLS:
            self.assertEqual(specifications[name], self.parent[name])
        self.assertEqual(len(specifications[TARGET]), 78)
        self.assertEqual(specifications[TARGET][:52], self.parent["gas_plus_temperature"])
        self.assertEqual(set(specifications[TARGET]), set(self.parent["gas_plus_temperature"]) | set(self.parent["gas_plus_humidity"]))
        self.assertFalse(any("PM" in column for column in specifications[TARGET]))

    def test_missing_duplicate_or_forbidden_input_rejected(self):
        for mode in ["missing", "duplicate", "forbidden"]:
            changed = {name: list(columns) for name, columns in self.parent.items()}
            if mode == "missing":
                changed["gas_plus_humidity"].pop()
            elif mode == "duplicate":
                changed["gas_plus_temperature"][-1] = changed["gas_plus_temperature"][-2]
            else:
                changed["gas_plus_temperature"][-1] = "long__SEQ__current"
            with self.assertRaises(ValueError):
                build_specifications(changed)

    def test_long_features_are_prefix_invariant(self):
        prefix, _, _ = build_long_history(self.raw.iloc[:75])
        pd.testing.assert_frame_equal(prefix, self.history.loc[prefix.index])
        changed = self.raw.copy()
        changed.loc[75:, METRICS] += 5
        future, _, _ = build_long_history(changed)
        pd.testing.assert_frame_equal(prefix, future.loc[prefix.index])

    def test_readiness_and_gap_reset(self):
        self.assertEqual(self.history.index[0], self.raw.timestamp_utc.iloc[30])
        changed = self.raw.copy()
        changed.loc[50:, "timestamp_utc"] += pd.Timedelta(minutes=2)
        history, _, _ = build_long_history(changed)
        forbidden = changed.timestamp_utc.iloc[50:80]
        self.assertFalse(history.index.isin(forbidden).any())
        self.assertIn(changed.timestamp_utc.iloc[80], history.index)

    def test_metadata_requires_exact_same_labels_and_folds(self):
        reference = pd.DataFrame({"timestamp_utc": pd.to_datetime(["2026-10-17T10:00:00Z"]), "day": ["2026-10-17"],
            "door_label": [0], "occupancy_count": [1], "cohort": ["development"], "fold": [0]})
        validate_metadata(reference, reference.copy())
        for column, value in [("door_label", 1), ("fold", -1), ("cohort", "benchmark")]:
            with self.assertRaises(AssertionError):
                validate_metadata(reference, reference.assign(**{column: value}))
        with self.assertRaises(ValueError):
            validate_metadata(reference, pd.concat([reference, reference]))

    def training(self):
        values = np.linspace(-2, 2, 40)
        training = pd.DataFrame({"signal": values, "door_label": (values > 0).astype(int), "day": "2026-10-17", "SEQ": 1,
            "occupancy_count": 1, "timestamp_utc": pd.Timestamp("2026-10-17T10:00:00Z")})
        validation = training.iloc[:4].copy().assign(day="2026-10-18", signal=[5.0, 6.0, 7.0, 8.0])
        return training, validation

    def test_fixed_fit_matches_original_helper(self):
        training, validation = self.training()
        current = fit_fixed(training, validation, ["signal"])
        _, previous = train_predict(training, validation, ["signal"])
        pd.testing.assert_frame_equal(current, previous)

    def test_invalid_fitting_partitions_rejected(self):
        training, validation = self.training()
        for first, second in [(training, validation.assign(day="2026-10-17")),
                              (training.assign(door_label=1), validation), (training, validation.assign(signal=np.nan))]:
            with self.assertRaises(ValueError):
                fit_fixed(first, second, ["signal"])

    def test_existing_destination_is_never_overwritten(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                ensure_new_destination(Path(directory))


if __name__ == "__main__":
    unittest.main()
