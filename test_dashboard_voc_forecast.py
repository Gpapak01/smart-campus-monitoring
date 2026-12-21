from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit import cache_resource
from streamlit.testing.v1 import AppTest

from compare_environment_forecasts import FEATURES as TRAINING_FEATURES, build_examples, forecast
from dashboard_mockup.kios_data import HistoryResult, live_room_view
from dashboard_mockup.voc_forecast import (
    FEATURES, MODEL_HASHES, MODEL_ROOT, VocForecast, attach_voc_forecast,
    forecast_input, load_voc_model, outlook_text, predict_voc,
)
from test_dashboard_kios import NOW, sample_frame


class VocForecastTests(unittest.TestCase):
    def minutes(self, start="2026-12-08 10:00", periods=150):
        index = pd.date_range(start, periods=periods, freq="min", tz="Asia/Nicosia")
        return pd.DataFrame({"VOC": 180 + 20 * np.sin(np.arange(periods) / 17), "n_VOC": 2}, index=index)

    def test_features_match_frozen_training_representation(self):
        self.assertEqual(FEATURES, TRAINING_FEATURES)
        for start in ("2026-12-08 10:00", "2026-07-08 22:30", "2026-10-25 01:00"):
            frame = self.minutes(start)
            expected = build_examples(frame, "VOC")
            for origin in expected.index[::17]:
                inputs, current = forecast_input(frame.tz_convert("UTC"), origin.tz_convert("UTC"))
                np.testing.assert_array_equal(inputs.iloc[0].to_numpy(), expected.loc[origin, FEATURES].to_numpy())
                self.assertEqual(current, expected.loc[origin, "current"])

    def test_inputs_need_no_future_outcome_and_ignore_future_changes(self):
        frame = self.minutes()
        origin = frame.index[70]
        inputs, current = forecast_input(frame, origin)
        truncated, truncated_current = forecast_input(frame.loc[:origin], origin)
        frame.loc[frame.index > origin, "VOC"] = 499
        changed, changed_current = forecast_input(frame, origin)
        pd.testing.assert_frame_equal(inputs, truncated)
        pd.testing.assert_frame_equal(inputs, changed)
        self.assertEqual(current, truncated_current)
        self.assertEqual(current, changed_current)

    def test_short_missing_invalid_and_low_coverage_history_are_withheld(self):
        frame = self.minutes()
        origin = frame.index[-1]
        cases = [frame.iloc[-30:], frame.drop(frame.index[-10]), frame.iloc[:-1], pd.DataFrame()]
        for column, value, positions in (("VOC", np.nan, [-10]), ("VOC", 501, [-1]),
                                         ("VOC", np.inf, [-1]), ("n_VOC", 1, list(range(-31, 0))),
                                         ("n_VOC", 1, [-2, -1])):
            changed = frame.copy()
            changed.iloc[positions, changed.columns.get_loc(column)] = value
            cases.append(changed)
        with patch("dashboard_mockup.voc_forecast.load_voc_model") as loader:
            for changed in cases:
                with self.subTest(rows=len(changed)):
                    result = predict_voc("0036", changed, origin.to_pydatetime())
                    self.assertIsNone(result.value)
                    self.assertIn("Forecast unavailable", outlook_text(result))
            loader.assert_not_called()

    def test_model_predicts_delta_then_adds_current_and_clips(self):
        frame = self.minutes()
        now = frame.index[-1].to_pydatetime()
        for delta, expected in ((10., None), (1000., 500.), (-1000., 1.)):
            with patch("dashboard_mockup.voc_forecast.load_voc_model") as loader:
                loader.return_value.predict.return_value = np.array([delta])
                result = predict_voc("0036", frame, now)
                self.assertEqual(result.value, result.current + delta if expected is None else expected)
                self.assertEqual(result.target - result.origin, pd.Timedelta(minutes=15))
                loader.assert_called_once_with("0036")

    def test_saved_models_reproduce_offline_predictions_without_fitting(self):
        frame = self.minutes()
        origin = frame.index[80]
        examples = build_examples(frame, "VOC").loc[[origin]]
        for board in MODEL_HASHES:
            with patch("sklearn.ensemble.HistGradientBoostingRegressor.fit", side_effect=AssertionError("No live fitting")):
                model = load_voc_model(board)
                expected, _ = forecast(model, examples, "VOC")
                result = predict_voc(board, frame.tz_convert("UTC"), origin.to_pydatetime())
            self.assertAlmostEqual(result.value, expected[0], places=12)

    def test_wrong_board_and_metadata_fail_closed(self):
        load_voc_model.cache_clear()
        with self.assertRaises(ValueError):
            load_voc_model("9999")
        with patch("dashboard_mockup.voc_forecast.joblib.load", return_value={"board_id": "0020"}):
            with self.assertRaises(ValueError):
                load_voc_model("0036")
        load_voc_model.cache_clear()

    def test_checksum_is_checked_before_deserialization(self):
        load_voc_model.cache_clear()
        with patch("dashboard_mockup.voc_forecast.Path.read_bytes", return_value=b"unexpected model"), \
             patch("dashboard_mockup.voc_forecast.joblib.load") as loader:
            with self.assertRaises(ValueError):
                load_voc_model("0036")
            loader.assert_not_called()
        load_voc_model.cache_clear()

    def test_loading_or_prediction_failures_do_not_expose_exception_details(self):
        frame = self.minutes()
        for failure in (FileNotFoundError("private/path?api_key=secret"), RuntimeError("secret")):
            with patch("dashboard_mockup.voc_forecast.load_voc_model", side_effect=failure):
                result = predict_voc("0036", frame, frame.index[-1].to_pydatetime())
                self.assertIsNone(result.value)
                self.assertNotIn("secret", result.reason)
                self.assertNotIn("private", result.reason)

    def test_invalid_predictions_and_unsupported_rooms_are_withheld(self):
        frame = self.minutes()
        now = frame.index[-1].to_pydatetime()
        for output in (np.array([np.nan]), np.array([np.inf]), np.array([]), np.array([1, 2])):
            with patch("dashboard_mockup.voc_forecast.load_voc_model") as loader:
                loader.return_value.predict.return_value = output
                self.assertIsNone(predict_voc("0036", frame, now).value)
        self.assertIsNone(predict_voc("9999", frame, now).value)

    def test_forecast_does_not_change_measured_conditions(self):
        view = live_room_view(HistoryResult("0036", sample_frame(), NOW, None), "Heating guide", NOW)
        with patch("dashboard_mockup.voc_forecast.load_voc_model") as loader:
            loader.return_value.predict.return_value = np.array([80.])
            attached = attach_voc_forecast(view, NOW)
        self.assertIsNone(view.room.voc_forecast)
        self.assertIsNone(view.forecast)
        self.assertEqual(attached.room.voc_forecast, 180.)
        self.assertEqual(replace(attached.conditions["voc"], outlook="", detail=view.conditions["voc"].detail),
                         view.conditions["voc"])
        self.assertIn("Now: below the selected response boundary (150)", attached.conditions["voc"].detail)
        for key in ("temperature", "humidity", "particles"):
            self.assertEqual(attached.conditions[key], view.conditions[key])

    def test_stale_failed_refresh_and_warmup_skip_inference(self):
        frame = sample_frame()
        old = frame.loc[frame.index < pd.Timestamp(NOW) - pd.Timedelta(minutes=5)]
        warmup = frame.copy()
        warmup.loc[warmup.index[-20:], "SEQ"] = np.arange(20)
        cases = [(old, None), (frame, "KIOS unavailable"), (warmup, None)]
        with patch("dashboard_mockup.voc_forecast.load_voc_model") as loader:
            for current, error in cases:
                view = live_room_view(HistoryResult("0036", current, NOW, error), "Heating guide", NOW)
                attached = attach_voc_forecast(view, NOW)
                self.assertIsNone(attached.room.voc_forecast)
                self.assertIn("Forecast unavailable", attached.conditions["voc"].outlook)
            loader.assert_not_called()

    def test_text_separates_direction_relative_boundaries_and_sustained_clearing(self):
        origin = pd.Timestamp("2026-12-08 23:50", tz="Asia/Nicosia")
        for value in (160., 140., 120.):
            text = outlook_text(VocForecast(origin, value=value, current=186.), active_response=True)
            self.assertIn("Expected to decrease", text)
            self.assertIn("09 Dec 00:00–09 Dec 00:05", text)
            self.assertNotIn("confidence", text)
            self.assertIn("not a safety assessment", text)
            if value <= 130:
                self.assertIn("sustained clearing is not confirmed", text)
        quiet = outlook_text(VocForecast(origin, value=80., current=78.))
        self.assertNotIn("clearing", quiet)
        self.assertIn("remain at or below", quiet)
        crossing = outlook_text(VocForecast(origin, value=160., current=78.))
        self.assertIn("would be above", crossing)
        self.assertNotIn("remain above", crossing)

    def test_artifacts_match_original_manifest(self):
        manifest = json.loads((MODEL_ROOT / "manifest.json").read_text(encoding="utf-8"))
        for board, expected in MODEL_HASHES.items():
            name = f"{board}_VOC_boosting.joblib"
            self.assertEqual(expected, manifest["outputs"][name])
            self.assertEqual(hashlib.sha256((MODEL_ROOT / name).read_bytes()).hexdigest(), expected)


class VocForecastAppTests(unittest.TestCase):
    def setUp(self):
        cache_resource.clear()
        self.addCleanup(cache_resource.clear)

    def make_app(self, frame=None):
        readings = sample_frame() if frame is None else frame

        class FakeStore:
            def get(self, board_id, hours, now):
                current = readings.copy()
                current.index += pd.Timestamp(now) - pd.Timestamp(NOW)
                return HistoryResult(board_id, current, now, None)

        with patch("dashboard_mockup.kios_data.RecentKiosStore", return_value=FakeStore()):
            return AppTest.from_file(str(Path(__file__).parent / "dashboard_mockup/app.py"), default_timeout=30).run()

    def test_live_forecast_card_marker_and_room_specific_inference(self):
        with patch("dashboard_mockup.voc_forecast.load_voc_model") as loader:
            loader.return_value.predict.return_value = np.array([65.])
            app = self.make_app()
            self.assertFalse(app.exception)
            self.assertEqual({call.args[0] for call in loader.call_args_list}, {"0020", "0036"})
            self.assertEqual(len(app.get("plotly_chart")), 0)
            for board in ("0036", "0020"):
                app.button(key=f"open_{board}").click().run()
                self.assertFalse(app.exception)
                markup = "".join(element.proto.body for element in app.get("html"))
                self.assertIn("15-MINUTE OUTLOOK", markup)
                self.assertIn("Estimated average: about 165", markup)
                self.assertNotIn("Not connected", markup)
                self.assertEqual("Door position · Experimental" in markup, board == "0036")
                spec = json.loads(app.get("plotly_chart")[0].proto.spec)
                self.assertEqual(len(spec["data"]), 2)
                self.assertEqual(spec["data"][1]["y"], [165.])
                target = pd.Timestamp(spec["data"][1]["x"][0])
                origin = pd.Timestamp(spec["layout"]["shapes"][-1]["x0"])
                self.assertEqual(target - origin, pd.Timedelta(minutes=15))
                self.assertEqual(pd.Timestamp(spec["data"][0]["x"][-1]), origin)
                self.assertGreater(pd.Timestamp(spec["layout"]["xaxis"]["range"][1]), target)
                for period in ("24 hours", "7 days", "2 hours"):
                    app.radio(key="trend_range").set_value(period).run()
                    plotted = json.loads(app.get("plotly_chart")[0].proto.spec)
                    target = pd.Timestamp(plotted["data"][1]["x"][0])
                    self.assertGreater(pd.Timestamp(plotted["layout"]["xaxis"]["range"][1]), target)
                self.assertTrue(any("saved room-specific model" in caption.value for caption in app.caption))
                app.radio(key="preview_trend").set_value("Particles").run()
                self.assertEqual(len(json.loads(app.get("plotly_chart")[0].proto.spec)["data"]), 1)
                self.assertFalse(any("Purple marker" in caption.value for caption in app.caption))
                app.radio(key="preview_trend").set_value("VOC").run()
                app.button(key="back_to_rooms").click().run()

    def test_model_failure_leaves_real_readings_and_no_fake_marker(self):
        with patch("dashboard_mockup.voc_forecast.load_voc_model", side_effect=RuntimeError("private secret")):
            app = self.make_app()
            app.button(key="open_0036").click().run()
        self.assertFalse(app.exception)
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("Forecast unavailable", markup)
        self.assertNotIn("private secret", markup)
        self.assertIn("22.0", markup)
        self.assertEqual(len(json.loads(app.get("plotly_chart")[0].proto.spec)["data"]), 1)


if __name__ == "__main__":
    unittest.main()
