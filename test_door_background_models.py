import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_door_background_models import CHANNELS, FAMILIES, background_day, build_contexts, columns_for
from compare_door_background_models import ensure_new_destination, fit_predict, forecasting_design, make_specs, rank_candidates
from compare_door_particle_sets import check_history


def synthetic_history():
    pieces = []
    for day in range(5):
        times = pd.date_range(pd.Timestamp("2026-11-01T08:00:00Z") + pd.Timedelta(days=day), periods=960, freq="30s")
        frame = pd.DataFrame(index=pd.DatetimeIndex(times, name="timestamp_utc"))
        for number, metric in enumerate(CHANNELS):
            values = pd.Series(20 + number * 4 + day * 0.1 + np.arange(len(times)) * 0.001 + np.sin(np.arange(len(times)) / 100), index=times)
            data = {"current": values}
            data.update({f"mean_{minutes}min": values.rolling(f"{minutes}min", min_periods=1).mean() for minutes in [1, 5, 10, 15]})
            data.update({f"std_{minutes}min": values.rolling(f"{minutes}min", min_periods=2).std().fillna(0) for minutes in [5, 15]})
            data.update({f"delta_{minutes}min": values - values.shift(minutes * 2).fillna(values.iloc[0]) for minutes in [5, 10, 15]})
            data["recent_5min_rate"] = data["delta_5min"] / 5
            data["preceding_5min_rate"] = (values.shift(10).fillna(values.iloc[0]) - values.shift(20).fillna(values.iloc[0])) / 5
            data["rate_change"] = data["recent_5min_rate"] - data["preceding_5min_rate"]
            for name, series in data.items():
                frame[f"long__{metric}__{name}"] = series
        pieces.append(frame.iloc[30:])
    return pd.concat(pieces)


class DoorBackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = synthetic_history()
        cls.design, cls.predictors = forecasting_design(cls.history)

    def test_sixteen_fixed_candidates_and_columns(self):
        specs = make_specs()
        self.assertEqual(len(specs), 16)
        self.assertEqual({spec["family"] for spec in specs.values()}, set(FAMILIES))
        columns = {"gas_only": [f"gas{number}" for number in range(26)],
                   "gas_plus_pm1_pm25_pm10": [f"particle{number}" for number in range(65)]}
        for spec in specs.values():
            expected = (26 if spec["group"] == "gas" else 65) + (len(spec["metrics"]) if spec["background"] else 0)
            self.assertEqual(len(columns_for(spec, columns)), expected)

    def test_past_origins_and_prefix_invariance(self):
        self.assertTrue(self.design.origin_utc.le(self.design.timestamp_utc - pd.Timedelta(minutes=5)).all())
        self.assertTrue(self.design.origin_utc.dt.strftime("%Y-%m-%d").eq(self.design.day).all())
        cutoff = pd.Timestamp("2026-11-05T11:00:00Z")
        prefix, _ = forecasting_design(self.history.loc[:cutoff])
        pd.testing.assert_frame_equal(prefix, self.design[self.design.timestamp_utc.le(cutoff)].reset_index(drop=True))
        changed = self.history.copy()
        changed.loc[changed.index > cutoff, :] += 1000
        result, _ = forecasting_design(changed)
        pd.testing.assert_frame_equal(prefix, result[result.timestamp_utc.le(cutoff)].reset_index(drop=True))

    def test_gap_resets_forecast_origin(self):
        history = self.history.copy()
        gap_start = pd.Timestamp("2026-11-03T11:00:00Z")
        history.index = history.index.where(history.index < gap_start, history.index + pd.Timedelta(minutes=3))
        result, _ = forecasting_design(history)
        restart = gap_start + pd.Timedelta(minutes=3)
        self.assertFalse(result.timestamp_utc.between(restart, restart + pd.Timedelta(minutes=5), inclusive="left").any())

    def test_excluded_day_and_training_cutoff(self):
        excluded = {"2026-11-02", "2026-11-05"}
        first, audit, _ = background_day(self.design, self.predictors, "2026-11-05", excluded, "test")
        self.assertFalse(first.empty)
        for row in audit:
            self.assertEqual(row["status"], "fitted")
            self.assertLess(pd.Timestamp(row["latest_training_target_utc"]), pd.Timestamp("2026-11-05T00:00:00Z"))
            self.assertFalse(set(row["training_days"].split(";")) & excluded)
        changed = self.history.copy()
        changed.loc[changed.index.strftime("%Y-%m-%d") == "2026-11-02", :] += 1000
        design, predictors = forecasting_design(changed)
        second, second_audit, _ = background_day(design, predictors, "2026-11-05", excluded, "test")
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(audit, second_audit)

    def test_no_self_fitting_or_future_effect(self):
        cutoff = pd.Timestamp("2026-11-05T11:00:00Z")
        first, audit, _ = background_day(self.design, self.predictors, "2026-11-05", set(), "test")
        changed = self.history.copy()
        changed.loc[changed.index > cutoff, :] += 1000
        design, predictors = forecasting_design(changed)
        second, second_audit, _ = background_day(design, predictors, "2026-11-05", set(), "test")
        pd.testing.assert_frame_equal(first[first.timestamp_utc.le(cutoff)], second[second.timestamp_utc.le(cutoff)])
        self.assertEqual(audit, second_audit)

    def test_particle_values_cannot_enter_gas_forecast(self):
        first, _, _ = background_day(self.design, self.predictors, "2026-11-05", set(), "test")
        changed = self.history.copy()
        particle_columns = [column for column in changed if "__PM" in column]
        changed[particle_columns] = changed[particle_columns] * 100 + 50
        design, predictors = forecasting_design(changed)
        second, _, _ = background_day(design, predictors, "2026-11-05", set(), "test")
        pd.testing.assert_frame_equal(first[["expected__VOC", "expected__NOx"]], second[["expected__VOC", "expected__NOx"]])

    def test_missing_history_no_fallback(self):
        rows, audit, models = background_day(self.design, self.predictors, "2026-11-02", set(), "test")
        self.assertTrue(rows.empty)
        self.assertFalse(models)
        self.assertEqual(audit[0]["status"], "insufficient_prior_history_no_fallback")

    def test_all_validation_and_benchmark_days_excluded(self):
        protocol = {"development_days": [f"2026-11-{day:02d}" for day in range(1, 10)],
                    "benchmark_days": ["2026-11-10"],
                    "outer_folds": [[f"2026-11-{day:02d}" for day in range(start, 10, 3)] for start in [1, 2, 3]]}
        contexts = build_contexts(protocol)
        self.assertEqual(len(contexts), 13)
        for name, spec in contexts.items():
            self.assertTrue(set(spec["evaluation_days"]) <= spec["excluded"])
            self.assertIn("2026-11-10", spec["excluded"])
            if "_inner" in name:
                self.assertTrue(contexts[name.split("_inner")[0]]["excluded"] <= spec["excluded"])

    def test_classifier_training_only_scaling_and_margin(self):
        training = pd.DataFrame({"timestamp_utc": pd.date_range("2026-11-01T08:00Z", periods=40, freq="30s"),
                                 "day": "2026-11-01", "SEQ": np.arange(40), "door_label": [0, 1] * 20,
                                 "occupancy_count": 1, "feature": np.tile([0.0, 2.0], 20)})
        validation = training.iloc[:6].copy()
        validation["day"] = "2026-11-02"
        validation["timestamp_utc"] += pd.Timedelta(days=1)
        validation["feature"] += 100
        for family in FAMILIES:
            pipeline, output = fit_predict(training, validation, {"family": family}, ["feature"])
            self.assertEqual(len(output), len(validation))
            self.assertTrue(set(output.prediction) <= {0, 1})
            if family in {"rbf_svm", "logistic_regression"}:
                np.testing.assert_array_equal(pipeline.named_steps["scaler"].mean_, [1.0])
            if family == "rbf_svm":
                self.assertFalse(pipeline.named_steps["model"].probability)
                self.assertTrue(output.score_kind.eq("svm_decision_margin_not_probability").all())
        with self.assertRaises(ValueError):
            fit_predict(training, training.iloc[:3], {"family": "rbf_svm"}, ["feature"])

    def test_ranking_and_no_overwrite(self):
        specs = make_specs()
        scores = pd.DataFrame([{"candidate": name, "balanced_accuracy": 0.6} for name in specs])
        columns = {name: list(range(28 if spec["background"] else 26)) for name, spec in specs.items()}
        ranking = rank_candidates(scores, specs, columns)
        self.assertEqual(ranking.iloc[0].candidate, "logistic_regression__gas__raw")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileExistsError):
                ensure_new_destination(Path(temporary))
            ensure_new_destination(Path(temporary) / "unused")

    def test_original_history_checks(self):
        check_history()


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        unittest.main()
