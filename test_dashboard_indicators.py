import unittest

import numpy as np
import pandas as pd

from review_dashboard_indicators import BOUNDARY, CHANNELS, ZONE, build_rule, detect_runs, expected_profile, five_minute, merge_sources, phase, scoring_days, valid_values


class IndicatorTests(unittest.TestCase):
    def series(self, values):
        return pd.Series(values, index=pd.date_range("2026-11-01", periods=len(values), freq="1min", tz=ZONE), dtype=float)

    def test_confirmation_and_recovery_are_causal(self):
        signal = self.series([0, 2, 2, 2, 2, 0, 0, 0])
        state, episodes = detect_runs(signal, signal.gt(1), signal.le(0), 3, 2)
        self.assertEqual(state.tolist(), [0, 0, 0, 1, 1, 1, 0, 0])
        self.assertEqual(episodes, [(1, 3, 6, "recovered")])

    def test_one_spike_does_not_confirm(self):
        signal = self.series([0, 2, 0, 2, 0])
        state, episodes = detect_runs(signal, signal.gt(1), signal.le(0), 2, 1)
        self.assertEqual(episodes, [])
        self.assertEqual(state.sum(), 0)

    def test_gap_resets_confirmation(self):
        signal = self.series([2, np.nan, 2, 2])
        state, episodes = detect_runs(signal, signal.gt(1), signal.le(0), 2, 1)
        self.assertTrue(pd.isna(state.iloc[1]))
        self.assertEqual(episodes, [(2, 3, 4, "window_end")])

    def test_gap_closes_existing_episode_as_unknown(self):
        signal = self.series([2, 2, np.nan, 0])
        _, episodes = detect_runs(signal, signal.gt(1), signal.le(0), 2, 1)
        self.assertEqual(episodes, [(0, 1, 2, "data_gap")])

    def test_clearing_does_not_use_future_values(self):
        signal = self.series([2, 2, 0, 2, 0, 0])
        state, _ = detect_runs(signal, signal.gt(1), signal.le(0), 2, 2)
        self.assertEqual(state.tolist(), [0, 1, 1, 1, 1, 0])

    def test_short_prefix_decisions_do_not_change(self):
        signal = self.series([0, 2, 2, 2, 0, 0])
        full, _ = detect_runs(signal, signal.gt(1), signal.le(0), 2, 2)
        prefix, _ = detect_runs(signal.iloc[:4], signal.iloc[:4].gt(1), signal.iloc[:4].le(0), 2, 2)
        np.testing.assert_equal(prefix.to_numpy(), full.iloc[:4].to_numpy())

    def test_five_minute_average_needs_real_coverage(self):
        signal = self.series([1] * 8)
        frame = pd.DataFrame({"VOC": signal, "n_VOC": 2})
        frame.loc[frame.index[2], "VOC"] = np.nan
        smooth = five_minute(frame, "VOC")
        self.assertTrue(smooth.iloc[:7].isna().all())
        self.assertEqual(smooth.iloc[7], 1)

    def test_not_enough_raw_samples(self):
        signal = self.series([1] * 5)
        frame = pd.DataFrame({"VOC": signal, "n_VOC": 1})
        self.assertTrue(five_minute(frame, "VOC").isna().all())

    def test_sanity_masks_not_physical_corrections(self):
        raw = pd.DataFrame({column: [1.0, np.inf] for column in CHANNELS})
        raw.loc[0, "BME_H"] = 101
        raw.loc[0, "VOC"] = 0
        raw.loc[0, "BATT"] = -1
        result = valid_values(raw)
        self.assertTrue(pd.isna(result.loc[0, "BME_H"]))
        self.assertTrue(pd.isna(result.loc[0, "VOC"]))
        self.assertEqual(result.loc[0, "BATT"], -1)
        self.assertTrue(result.iloc[1].isna().all())
        self.assertEqual(raw.loc[0, "VOC"], 0)

    def test_merge_requires_identical_overlaps(self):
        base = pd.DataFrame({column: [1.0] for column in CHANNELS + ["SEQ"]})
        base["timestamp"] = pd.Timestamp("2026-11-01", tz="UTC")
        base["device"] = "0036"
        base["board_id"] = "0036"
        merged, removed = merge_sources([base, base.copy()])
        self.assertEqual((len(merged), removed), (1, 1))
        changed = base.copy()
        changed["VOC"] = 2
        with self.assertRaises(AssertionError):
            merge_sources([base, changed])

    def test_later_values_cannot_change_development_profile(self):
        index = pd.date_range("2026-11-01", "2026-11-25", freq="1min", tz=ZONE)
        signal = pd.Series(20 + np.sin(index.hour / 24 * 2 * np.pi), index=index)
        expected, cutoff = expected_profile(signal, "recent")
        altered = signal.copy()
        altered.loc[altered.index > BOUNDARY] = 999
        other, other_cutoff = expected_profile(altered, "recent")
        pd.testing.assert_series_equal(expected, other)
        self.assertEqual(cutoff, other_cutoff)

    def test_partition_uses_minute_start(self):
        index = pd.DatetimeIndex([BOUNDARY, BOUNDARY + pd.Timedelta(minutes=1)])
        self.assertEqual(phase(index, "recent").tolist(), ["development", "later_review"])

    def test_midnight_end_label_belongs_to_previous_day(self):
        index = pd.DatetimeIndex([BOUNDARY + pd.Timedelta(minutes=1), BOUNDARY + pd.Timedelta(days=1)])
        self.assertEqual(scoring_days(index), 1)

    def test_daily_pm_requires_full_span(self):
        signal = self.series([20] * 1439)
        frame = pd.DataFrame({"PM2.5": signal, "n_PM2.5": 2})
        spec = {"metric": "PM2.5", "kind": "daily", "threshold": 15}
        result, _, _, _, _ = build_rule(frame, spec)
        self.assertTrue(result.isna().all())

    def test_daily_pm_becomes_available_and_rejects_long_outage(self):
        signal = self.series([20] * 1500)
        frame = pd.DataFrame({"PM2.5": signal, "n_PM2.5": 2})
        spec = {"metric": "PM2.5", "kind": "daily", "threshold": 15}
        result, _, _, _, _ = build_rule(frame, spec)
        self.assertEqual(result.iloc[1439], 20)
        frame.loc[frame.index[500:505], "PM2.5"] = np.nan
        frame.loc[frame.index[500:505], "n_PM2.5"] = 0
        result, _, _, _, _ = build_rule(frame, spec)
        self.assertTrue(pd.isna(result.iloc[1439]))

    def test_relative_reference_requires_twenty_four_hour_span(self):
        signal = self.series([1] * 1444 + [20] * 12)
        frame = pd.DataFrame({"PM2.5": signal, "n_PM2.5": 2})
        spec = {"metric": "PM2.5", "kind": "relative"}
        result, _, _, _, _ = build_rule(frame, spec)
        self.assertTrue(result.iloc[:1444].isna().all())
        self.assertTrue(result.iloc[1444:].notna().all())


if __name__ == "__main__":
    unittest.main()
