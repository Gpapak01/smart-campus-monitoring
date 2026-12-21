from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests
from streamlit import cache_resource
from streamlit.testing.v1 import AppTest

from dashboard_mockup.kios_data import (
    HistoryResult, KiosClient, KiosError, RecentKiosStore, live_room_view,
    read_dashboard_key, readings_frame, trend_values,
)
from download_experiment_data import SENSOR_FIELDS


NOW = datetime(2026, 12, 7, 14, 30, tzinfo=timezone.utc)


def sample_row(stamp, sequence=1, **overrides):
    row = {field: "0" for field in SENSOR_FIELDS}
    row.update({"created_at": pd.Timestamp(stamp).isoformat().replace("+00:00", "Z"), "ID": "0036",
                "SEQ": str(sequence), "SEN_T": "22.0", "SEN_H": "45.0", "BME_T": "24.0", "BME_H": "40.0",
                "PRESS": "1000", "VOC": "100", "NOx": "1", "PM1": "2", "PM2.5": "2", "PM4": "2",
                "PM10": "2", "BATT": "-1", **overrides})
    return row


def sample_frame(hours=28, **overrides):
    stamps = pd.date_range(NOW - timedelta(hours=hours), NOW - timedelta(seconds=30), freq="30s")
    return readings_frame([sample_row(stamp, sequence, **overrides) for sequence, stamp in enumerate(stamps)])


class FakeClient:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.recent = []

    def daily(self, board_id, day):
        self.calls.append(("daily", board_id, day))
        if self.fail:
            raise KiosError("KIOS is unavailable.")
        stamp = datetime.combine(day, datetime.min.time(), timezone.utc)
        return [sample_row(stamp, ID=board_id)]

    def latest(self, board_id, now):
        self.calls.append(("latest", board_id))
        if self.fail:
            raise KiosError("KIOS is unavailable.")
        return self.recent


class KiosClientTests(unittest.TestCase):
    def test_only_read_key_is_selected_from_server_environment(self):
        with patch.dict("os.environ", {"KIOS_NODE_0036_READ_KEY": "server-read-secret"}):
            self.assertEqual(read_dashboard_key("0036"), "server-read-secret")
        with self.assertRaises(KiosError):
            read_dashboard_key("9999")

    def test_network_exception_does_not_expose_request_url_or_key(self):
        with patch("dashboard_mockup.kios_data.read_dashboard_key", return_value="secret"), \
             patch("dashboard_mockup.kios_data.requests.get", side_effect=requests.ConnectionError("url?api_key=secret")):
            with self.assertRaises(KiosError) as caught:
                KiosClient().request("0036", {"results": 120})
        self.assertNotIn("secret", str(caught.exception))
        self.assertNotIn("api_key", str(caught.exception))

    def test_local_file_selects_only_the_requested_read_setting(self):
        content = 'KIOS_NODE_0036_WRITE_KEY=write-secret\nKIOS_NODE_0036_READ_KEY="read-secret"\n'
        with patch.dict("os.environ", {}, clear=True), \
             patch("dashboard_mockup.kios_data.Path.read_text", return_value=content):
            self.assertEqual(read_dashboard_key("0036"), "read-secret")
            with self.assertRaises(KiosError):
                read_dashboard_key("0020")

    def test_daily_requests_do_not_mix_results_with_date_filters(self):
        client = KiosClient()
        with patch.object(client, "request", return_value={"channel": {"id": 123}, "feeds": []}) as request:
            self.assertEqual(client.daily("0036", NOW.date()), [])
        parameters = request.call_args.args[1]
        self.assertEqual(set(parameters), {"start", "end"})

    def test_wrong_channel_and_ignored_date_filters_are_rejected(self):
        client = KiosClient()
        for payload in ({"channel": {"id": 124}, "feeds": []},
                        {"channel": {"id": 123}, "feeds": [sample_row(NOW - timedelta(days=2))]}):
            with patch.object(client, "request", return_value=payload), self.assertRaises(KiosError):
                client.daily("0036", NOW.date())


class RecentStoreTests(unittest.TestCase):
    def test_short_ranges_bootstrap_daily_context_and_do_not_repeat_requests(self):
        client = FakeClient()
        store = RecentKiosStore(client)
        result = store.get("0036", 2, NOW)
        calls = len(client.calls)
        self.assertIsNone(result.error)
        self.assertGreaterEqual(calls, 2)
        store.get("0036", 2, NOW + timedelta(seconds=10))
        self.assertEqual(len(client.calls), calls)
        store.get("0036", 2, NOW + timedelta(seconds=31))
        self.assertEqual(client.calls[-1][0], "latest")

    def test_extended_range_fetches_only_missing_days(self):
        client = FakeClient()
        store = RecentKiosStore(client)
        store.get("0036", 2, NOW)
        store.get("0036", 168, NOW + timedelta(seconds=1))
        days = [call[2] for call in client.calls if call[0] == "daily"]
        self.assertEqual(len(days), len(set(days)))
        self.assertLessEqual(len(days), 8)

    def test_failure_retains_cached_observations_and_throttles_retries(self):
        client = FakeClient()
        store = RecentKiosStore(client)
        previous = store.get("0036", 2, NOW)
        client.fail = True
        failed = store.get("0036", 2, NOW + timedelta(seconds=60))
        pd.testing.assert_frame_equal(previous.frame, failed.frame)
        self.assertEqual(previous.fetched_at, failed.fetched_at)
        self.assertIsNotNone(failed.error)
        attempts = len(client.calls)
        store.get("0036", 2, NOW + timedelta(seconds=65))
        self.assertEqual(len(client.calls), attempts)

    def test_cold_start_failure_does_not_fall_back_to_demo(self):
        client = FakeClient()
        client.fail = True
        store = RecentKiosStore(client)
        result = store.get("0036", 2, NOW)
        self.assertTrue(result.frame.empty)
        attempts = len(client.calls)
        store.get("0036", 2, NOW + timedelta(seconds=5))
        self.assertEqual(attempts, len(client.calls))
        view = live_room_view(result, "Heating guide", NOW)
        self.assertTrue(np.isnan(view.room.temperature))
        self.assertIsNone(view.observed_at)
        self.assertTrue(all(condition.value == "—" for condition in view.conditions.values()))

    def test_conflicting_duplicates_are_not_silently_overwritten(self):
        client = FakeClient()
        store = RecentKiosStore(client)
        store.get("0036", 2, NOW)
        stamp = min(store.cache["0036"].rows)
        client.recent = [sample_row(stamp, SEN_T="60")]
        result = store.get("0036", 2, NOW + timedelta(seconds=60))
        self.assertIn("conflicting", result.error)
        self.assertEqual(store.cache["0036"].rows[stamp]["SEN_T"], "22.0")

    def test_latest_overlap_is_deduplicated_and_long_gap_is_backfilled(self):
        client = FakeClient()
        store = RecentKiosStore(client)
        previous = store.get("0036", 2, NOW)
        newest = max(store.cache["0036"].rows)
        client.recent = [store.cache["0036"].rows[newest], sample_row(NOW, 2)]
        result = store.get("0036", 2, NOW + timedelta(seconds=31))
        self.assertEqual(len(result.frame), len(previous.frame) + 1)
        daily_count = sum(call[0] == "daily" for call in client.calls)
        store.get("0036", 2, NOW + timedelta(seconds=62))
        self.assertEqual(sum(call[0] == "daily" for call in client.calls), daily_count)
        client.recent = [sample_row(NOW + timedelta(hours=2), 3)]
        result = store.get("0036", 2, NOW + timedelta(hours=2, seconds=31))
        self.assertGreater(sum(call[0] == "daily" for call in client.calls), daily_count)
        self.assertIn(pd.Timestamp(NOW + timedelta(hours=2)), result.frame.index)

    def test_future_observations_are_rejected(self):
        client = FakeClient()
        store = RecentKiosStore(client)
        store.get("0036", 2, NOW)
        client.recent = [sample_row(NOW + timedelta(hours=1))]
        result = store.get("0036", 2, NOW + timedelta(seconds=31))
        self.assertIn("future-dated", result.error)
        self.assertNotIn(pd.Timestamp(NOW + timedelta(hours=1)), result.frame.index)

    def test_unknown_room_and_unbounded_ranges_are_rejected(self):
        store = RecentKiosStore(FakeClient())
        for board, hours, now in (("9999", 2, NOW), ("0036", 10000, NOW), ("0036", 2, NOW.replace(tzinfo=None))):
            with self.assertRaises(ValueError):
                store.get(board, hours, now)


class LivePresentationTests(unittest.TestCase):
    def setUp(self):
        self.frame = sample_frame()

    def view(self, frame=None, now=NOW):
        return live_room_view(HistoryResult("0036", self.frame if frame is None else frame, NOW, None), "Heating guide", now)

    def test_real_values_and_covered_daily_average_replace_demo_values(self):
        view = self.view()
        self.assertEqual(view.conditions["temperature"].value, "22.0")
        self.assertEqual(view.room.pm25_24h, 2.0)
        self.assertFalse(view.room.stale)
        self.assertIsNone(view.room.voc_forecast)
        self.assertEqual(view.conditions["voc"].outlook, "")

    def test_staleness_uses_source_timestamp_not_fetch_time(self):
        frame = self.frame.loc[self.frame.index <= pd.Timestamp(NOW) - pd.Timedelta(minutes=10)]
        view = self.view(frame)
        self.assertTrue(view.room.stale)
        self.assertTrue(all(condition.value == "—" for condition in view.conditions.values()))
        self.assertFalse(trend_values(view.minutes, "VOC", 2, NOW).dropna().empty)

    def test_new_sensor_context_does_not_claim_gas_or_daily_readiness(self):
        frame = self.frame.loc[self.frame.index >= pd.Timestamp(NOW) - pd.Timedelta(minutes=10)]
        view = self.view(frame)
        self.assertEqual(view.conditions["temperature"].value, "22.0")
        self.assertEqual(view.conditions["voc"].tone, "muted")
        self.assertIsNone(view.room.pm25_24h)

    def test_invalid_values_and_no_completed_minute_do_not_become_normal(self):
        invalid = self.frame.copy()
        invalid.loc[invalid.index >= pd.Timestamp(NOW) - pd.Timedelta(minutes=6), "SEN_H"] = 999
        view = self.view(invalid)
        self.assertEqual(view.conditions["humidity"].value, "—")
        fresh = readings_frame([sample_row(NOW + timedelta(seconds=10))])
        view = self.view(fresh, NOW + timedelta(seconds=15))
        self.assertEqual(view.conditions["temperature"].tone, "muted")

    def test_duration_rules_are_calculated_from_readings(self):
        frame = self.frame.copy()
        frame.loc[frame.index >= pd.Timestamp(NOW) - pd.Timedelta(hours=2), "VOC"] = 200
        view = self.view(frame)
        self.assertTrue(view.room.voc_active)
        self.assertEqual(view.conditions["voc"].tone, "attention")

    def test_trend_ranges_use_real_times_and_keep_data_gaps(self):
        frame = self.frame.drop(self.frame.loc[(self.frame.index > pd.Timestamp(NOW) - pd.Timedelta(minutes=50)) &
                                              (self.frame.index < pd.Timestamp(NOW) - pd.Timedelta(minutes=35))].index)
        view = self.view(frame)
        signal = trend_values(view.minutes, "Temperature", 2, NOW)
        self.assertEqual(str(signal.index.tz), "Asia/Nicosia")
        self.assertTrue(signal.isna().any())
        self.assertTrue(signal.dropna().eq(22).all())
        self.assertGreaterEqual(signal.index.min(), pd.Timestamp(NOW) - pd.Timedelta(hours=2))
        self.assertIsNone(view.room.pm25_24h)


class LiveAppTests(unittest.TestCase):
    def setUp(self):
        cache_resource.clear()
        self.addCleanup(cache_resource.clear)

    def test_live_app_uses_mocked_kios_and_saved_forecast(self):
        frame = sample_frame()
        class FakeStore:
            def get(self, board_id, hours, now):
                offset = pd.Timestamp(now) - pd.Timestamp(NOW)
                current = frame.copy()
                current.index += offset
                return HistoryResult(board_id, current, now, None)
        with patch("dashboard_mockup.kios_data.RecentKiosStore", return_value=FakeStore()):
            app = AppTest.from_file("dashboard_mockup/app.py", default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.selectbox(key="preview_room").disabled)
            self.assertTrue(app.selectbox(key="preview_scenario").disabled)
            self.assertFalse(app.radio(key="preview_profile").disabled)
            app.radio(key="preview_profile").set_value("Guide not selected").run()
            self.assertFalse(app.exception)
            markup = "".join(element.proto.body for element in app.get("html"))
            self.assertIn("No guide", markup)
            self.assertIn("22.0", markup)
            app.button(key="open_0036").click().run()
            self.assertFalse(app.exception)
            spec = json.loads(app.get("plotly_chart")[0].proto.spec)
            self.assertEqual(len(spec["data"]), 2)
            self.assertTrue(any("saved room-specific model" in caption.value for caption in app.caption))
            self.assertFalse(app.radio(key="trend_range").disabled)
            for period in ("24 hours", "7 days", "2 hours"):
                app.radio(key="trend_range").set_value(period).run()
                self.assertFalse(app.exception)
            app.radio(key="data_mode").set_value("Demo").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.radio(key="trend_range").value, "2 hours")


if __name__ == "__main__":
    unittest.main()
