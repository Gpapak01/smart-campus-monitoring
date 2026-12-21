import unittest

import numpy as np
import pandas as pd

from compare_environment_forecasts import FEATURES, TRAIN_END, VALIDATION_END, ZONE, action_tables, build_examples, endpoint_counts, error_metrics, evaluation_rows, fit_model, forecast, select_candidate, training_rows, warning_times


class ForecastTests(unittest.TestCase):
    def frame(self, start="2026-11-01", periods=180):
        index = pd.date_range(start, periods=periods, freq="1min", tz=ZONE)
        return pd.DataFrame({"VOC": 50 + np.arange(periods, dtype=float), "n_VOC": 2}, index=index)

    def test_target_is_five_minute_average_fifteen_minutes_ahead(self):
        frame = self.frame()
        examples = build_examples(frame, "VOC")
        origin = frame.index[70]
        row = examples.loc[origin]
        self.assertEqual(row.actual, frame.VOC.iloc[81:86].mean())
        self.assertEqual(row.current, frame.VOC.iloc[66:71].mean())
        self.assertEqual(row.target_utc-row.origin_utc, pd.Timedelta(minutes=15))
        self.assertEqual(row.actual_delta, 15)

    def test_future_changes_do_not_change_origin_features(self):
        frame = self.frame()
        original = build_examples(frame, "VOC")
        altered = frame.copy()
        altered.loc[altered.index > frame.index[70], "VOC"] += 100
        changed = build_examples(altered, "VOC")
        np.testing.assert_array_equal(original.loc[frame.index[70], FEATURES], changed.loc[frame.index[70], FEATURES])
        self.assertNotEqual(original.loc[frame.index[70], "actual"], changed.loc[frame.index[70], "actual"])

    def test_thirty_minutes_history_and_future_outcome_are_required(self):
        frame = self.frame()
        examples = build_examples(frame, "VOC")
        self.assertEqual(examples.index[0], frame.index[30])
        self.assertEqual(examples.index[-1], frame.index[-16])
        self.assertEqual(len(examples), len(frame)-45)

    def test_gap_is_not_interpolated_or_shifted_away(self):
        frame = self.frame()
        frame.loc[frame.index[80], "VOC"] = np.nan
        examples = build_examples(frame, "VOC")
        self.assertNotIn(frame.index[70], examples.index)
        self.assertNotIn(frame.index[90], examples.index)
        self.assertIn(frame.index[120], examples.index)

    def test_low_raw_coverage_excludes_examples(self):
        frame = self.frame()
        frame.n_VOC = 1
        self.assertTrue(build_examples(frame, "VOC").empty)

    def test_feature_clock_is_known_target_hour(self):
        frame = self.frame(start="2026-11-01 10:00")
        examples = build_examples(frame, "VOC")
        origin = frame.index[45]
        self.assertAlmostEqual(examples.loc[origin, "target_hour_sin"], np.sin(2*np.pi*11/24))
        self.assertAlmostEqual(examples.loc[origin, "target_hour_cos"], np.cos(2*np.pi*11/24))

    def test_training_targets_never_cross_cutoff(self):
        frame = self.frame(start="2026-11-18 20:00", periods=600)
        examples = build_examples(frame, "VOC")
        training = training_rows(examples, TRAIN_END)
        self.assertTrue(training.target_utc.le(TRAIN_END).all())
        self.assertTrue(training.origin_utc.dt.minute.mod(5).eq(0).all())
        self.assertEqual(training.origin_utc.max(), TRAIN_END-pd.Timedelta(minutes=15))

    def test_validation_is_chronological_and_purges_horizon_tail(self):
        examples = build_examples(self.frame(start="2026-11-18 20:00", periods=600), "VOC")
        selected = evaluation_rows(examples, "validation")
        self.assertTrue(selected.origin_utc.ge(TRAIN_END).all())
        self.assertTrue(selected.target_utc.le(VALIDATION_END).all())

    def test_selection_uses_mae_and_fixed_tie_order(self):
        scores = pd.DataFrame({"candidate": ["boosting", "ridge", "persistence"], "mae": [1.0, 1.0, 1.0]})
        self.assertEqual(select_candidate(scores), "persistence")
        scores.loc[scores.candidate.eq("boosting"), "mae"] = 0.9
        self.assertEqual(select_candidate(scores), "boosting")

    def test_scaler_is_fitted_on_training_features_only(self):
        training = build_examples(self.frame(), "VOC")
        model = fit_model(training, "ridge")
        np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, training[FEATURES].mean())
        predicted, _ = forecast(model, training, "VOC")
        self.assertTrue(np.isfinite(predicted).all())

    def test_prediction_adds_change_and_clips_to_sensor_bounds(self):
        class FakeModel:
            def predict(self, features):
                return np.full(len(features), 1000)
        evaluation = build_examples(self.frame(), "VOC")
        predicted, raw = forecast(FakeModel(), evaluation, "VOC")
        self.assertTrue((predicted == 500).all())
        self.assertTrue((raw > 500).all())

    def test_error_metrics_are_in_original_units(self):
        result = error_metrics([1, 3], [2, 1])
        self.assertEqual(result["mae"], 1.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(2.5))
        self.assertEqual(result["bias"], -0.5)

    def test_warning_requires_three_consecutive_origins(self):
        times = self.frame(periods=8).index
        self.assertEqual(warning_times(times, [False, True, True, True, True, False, True, True]), [times[3]])

    def test_warning_resets_on_missing_origin(self):
        times = pd.DatetimeIndex([pd.Timestamp("2026-11-23 10:00", tz=ZONE), pd.Timestamp("2026-11-23 10:01", tz=ZONE), pd.Timestamp("2026-11-23 10:03", tz=ZONE)])
        self.assertEqual(warning_times(times, [True, True, True]), [])

    def test_warning_prefix_does_not_depend_on_future_predictions(self):
        times = self.frame(periods=8).index
        full = warning_times(times, [True]*8)
        prefix = warning_times(times[:4], [True]*4)
        self.assertEqual(full, prefix)

    def scenario(self, early_start=15):
        times = pd.date_range("2026-11-23 10:00", periods=61, freq="1min", tz=ZONE).tz_convert("UTC")
        positions = np.arange(len(times))
        current = np.where(positions < 30, 200.0, 100.0)
        frame = pd.DataFrame({"board_id": "0036", "metric": "VOC", "stage": "test", "origin_utc": times,
                              "current": current, "actual": np.where(positions+15 < 30, 200.0, 100.0),
                              "current_status": np.where(positions < 34, 1, 0), "persistence": current,
                              "ridge": np.where(positions < early_start, 200.0, 100.0), "boosting": current})
        episodes = pd.DataFrame([{"dataset": "recent", "board_id": "0036", "rule": "VOC_relative_response",
                                  "ending": "recovered", "end_utc_exclusive": times[34].isoformat()}])
        return frame, episodes

    def test_known_recovery_gets_a_causal_early_warning(self):
        frame, episodes = self.scenario()
        summary, warnings, events, _ = action_tables(frame, episodes)
        selected = summary[summary.candidate.eq("ridge")].iloc[0]
        self.assertEqual(selected.events_with_early_warning, 1)
        self.assertEqual(selected.supported_warning_runs, 1)
        self.assertEqual(warnings[warnings.candidate.eq("ridge")].lead_minutes.iloc[0], 13)
        self.assertTrue(events[events.candidate.eq("ridge")].evaluable.all())

    def test_too_early_warning_is_not_credited_outside_horizon(self):
        frame, episodes = self.scenario(early_start=5)
        summary, _, _, _ = action_tables(frame, episodes)
        selected = summary[summary.candidate.eq("ridge")].iloc[0]
        self.assertEqual(selected.events_with_early_warning, 0)
        self.assertEqual(selected.unsupported_warning_runs, 1)

    def test_persistence_cannot_anticipate_recovery_before_signal_changes(self):
        frame, episodes = self.scenario()
        summary, _, _, _ = action_tables(frame, episodes)
        self.assertEqual(summary[summary.candidate.eq("persistence")].warning_runs.iloc[0], 0)

    def test_endpoint_recovery_excludes_already_low_current_signal(self):
        frame, _ = self.scenario()
        result = endpoint_counts(frame, "VOC", "persistence")
        recovery = next(row for row in result if row["question"] == "VOC_recovery_at_horizon")
        self.assertEqual(recovery["eligible_origins"], 30)
        self.assertEqual(recovery["false_negative"], 15)
        self.assertEqual(recovery["true_positive"], 0)


if __name__ == "__main__":
    unittest.main()
