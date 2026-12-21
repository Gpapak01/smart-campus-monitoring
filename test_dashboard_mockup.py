from __future__ import annotations

import json
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard_mockup.demo_data import (
    PROFILES,
    SCENARIOS,
    apply_scenario,
    build_conditions,
    example_rooms,
    review_items,
)


APP_PATH = Path(__file__).parent / "dashboard_mockup" / "app.py"


class PreviewConditionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.room = example_rooms()[1]

    def test_default_rooms_are_distinct_and_not_mutated(self) -> None:
        changed = apply_scenario(self.room, "VOC response")
        self.assertNotEqual(changed.voc, self.room.voc)
        self.assertEqual(example_rooms()[1], self.room)
        self.assertEqual({room.board_id for room in example_rooms()}, {"0020", "0036"})

    def test_every_scenario_and_profile_has_four_conditions(self) -> None:
        for scenario in SCENARIOS:
            for profile in PROFILES:
                with self.subTest(scenario=scenario, profile=profile):
                    conditions = build_conditions(apply_scenario(self.room, scenario), profile)
                    self.assertEqual(set(conditions), {"temperature", "humidity", "particles", "voc"})

    def test_temperature_profile_changes_comparison(self) -> None:
        room = replace(self.room, temperature=25.0, temperature_confirmed=True)
        self.assertEqual(build_conditions(room, "Heating guide")["temperature"].tone, "warm")
        self.assertEqual(build_conditions(room, "Cooling guide")["temperature"].tone, "ok")
        self.assertEqual(build_conditions(room, "Guide not selected")["temperature"].tone, "muted")

    def test_temperature_boundaries_are_inclusive(self) -> None:
        for profile in ("Heating guide", "Cooling guide"):
            for boundary in PROFILES[profile]:
                with self.subTest(profile=profile, boundary=boundary):
                    room = replace(self.room, temperature=boundary, temperature_confirmed=True)
                    self.assertEqual(build_conditions(room, profile)["temperature"].tone, "ok")

    def test_confirmation_is_not_inferred_from_one_value(self) -> None:
        room = replace(self.room, temperature=28.0, humidity=65.0)
        conditions = build_conditions(room, "Heating guide")
        self.assertEqual(conditions["temperature"].tone, "neutral")
        self.assertEqual(conditions["humidity"].tone, "neutral")
        self.assertFalse(review_items(conditions))

    def test_humidity_informational_band_is_not_alert(self) -> None:
        for humidity in (50.1, 55.0, 60.0):
            with self.subTest(humidity=humidity):
                room = replace(self.room, humidity=humidity, humidity_confirmed=True)
                self.assertEqual(build_conditions(room, "Heating guide")["humidity"].tone, "neutral")

    def test_sustained_humidity_outside_monitoring_band(self) -> None:
        for humidity in (29.0, 61.0):
            room = replace(self.room, humidity=humidity, humidity_confirmed=True)
            self.assertEqual(build_conditions(room, "Heating guide")["humidity"].tone, "attention")

    def test_recent_particle_peak_is_not_24_hour_exceedance(self) -> None:
        room = apply_scenario(self.room, "Particle rise")
        condition = build_conditions(room, "Heating guide")["particles"]
        self.assertEqual(condition.status, "Sustained particle rise")
        self.assertLess(room.pm25_24h, 15)
        self.assertGreater(room.pm25, 15)

    def test_long_average_does_not_depend_on_current_peak(self) -> None:
        room = apply_scenario(self.room, "24-hour particle elevation")
        condition = build_conditions(room, "Heating guide")["particles"]
        self.assertEqual(condition.status, "24-hour estimate above reference")
        self.assertLess(room.pm25, 15)

    def test_low_coverage_cannot_claim_long_average(self) -> None:
        room = replace(self.room, pm25_24h=200.0, coverage_24h=94.9)
        condition = build_conditions(room, "Heating guide")["particles"]
        self.assertEqual(condition.tone, "muted")
        self.assertIn("unavailable", condition.detail)

    def test_short_history_suppresses_forecast_and_long_average(self) -> None:
        room = replace(apply_scenario(self.room, "Insufficient history"), voc_forecast=140.0)
        conditions = build_conditions(room, "Heating guide")
        self.assertIn("unavailable", conditions["voc"].outlook)
        self.assertNotIn("Expected index: 140", conditions["voc"].outlook)
        self.assertEqual(conditions["voc"].tone, "muted")
        self.assertEqual(conditions["particles"].tone, "muted")

    def test_stale_data_suppresses_values_actions_and_forecasts(self) -> None:
        room = replace(apply_scenario(self.room, "VOC response"), observed_age_seconds=2700)
        conditions = build_conditions(room, "Heating guide")
        self.assertFalse(review_items(conditions))
        for condition in conditions.values():
            self.assertEqual(condition.value, "—")
            self.assertEqual(condition.tone, "muted")
            self.assertEqual(condition.outlook, "")
            self.assertEqual(condition.action, "")

    def test_voc_level_direction_and_forecast_are_separate(self) -> None:
        condition = build_conditions(apply_scenario(self.room, "VOC response"), "Heating guide")["voc"]
        self.assertEqual(condition.value, "186")
        self.assertIn("decreasing", condition.description)
        self.assertIn("162", condition.outlook)
        self.assertIn("above", condition.outlook)

    def test_one_high_voc_value_does_not_confirm_a_sustained_response(self) -> None:
        room = replace(self.room, voc=186.0, voc_active=False)
        condition = build_conditions(room, "Heating guide")["voc"]
        self.assertEqual(condition.status, "Response not yet confirmed")
        self.assertEqual(condition.tone, "neutral")

    def test_bad_controls_fail_explicitly(self) -> None:
        with self.assertRaises(ValueError):
            apply_scenario(self.room, "live")
        with self.assertRaises(ValueError):
            build_conditions(self.room, "unverified campus policy")


class DoorDisplayTests(unittest.TestCase):
    def test_confirmation(self):
        from dashboard_mockup.door_display import update_door

        def packet(minute, state):
            return {"delivery_kind": "live", "source_timestamp_utc": f"2026-12-18T12:{minute:02}:00+00:00",
                    "rows": [{"key": "door_E2", "state": state}]}

        first = update_door(None, packet(0, "Closed"))
        pending = update_door(first, packet(1, "Open"))
        self.assertEqual(pending.state, "Closed")
        self.assertTrue(pending.pending)
        self.assertEqual(update_door(pending, packet(1, "Open")), pending)
        self.assertEqual(update_door(pending, packet(2, "Closed")).state, "Closed")
        self.assertEqual(update_door(pending, packet(2, "Open")).state, "Open")
        self.assertTrue(update_door(pending, packet(4, "Open")).pending)
        self.assertIsNone(update_door(pending, packet(2, "Unavailable")))
        self.assertIsNone(update_door(pending, dict(packet(2, "Open"), delivery_kind="delayed_replay_not_live_detection")))


class PreviewAppTests(unittest.TestCase):
    def make_app(self) -> AppTest:
        app = AppTest.from_file(str(APP_PATH), default_timeout=20)
        app.session_state["data_mode"] = "Demo"
        return app.run()

    def test_initial_app_renders(self) -> None:
        app = self.make_app()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.sidebar.selectbox), 0)
        self.assertEqual(app.selectbox(key="preview_room").value, "0036")
        self.assertEqual(app.selectbox(key="preview_scenario").value, "VOC response")
        self.assertEqual({button.key for button in app.button}, {"open_0020", "open_0036"})
        self.assertEqual(len(app.get("plotly_chart")), 0)

    def test_room_navigation_renders_only_selected_details(self) -> None:
        app = self.make_app()
        for board_id in ("0036", "0020"):
            app.button(key=f"open_{board_id}").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["active_room"], board_id)
            self.assertEqual({button.key for button in app.button}, {"back_to_rooms"})
            self.assertEqual(len(app.get("plotly_chart")), 1)
            markup = "".join(element.proto.body for element in app.get("html"))
            self.assertNotIn("Not connected", markup)
            self.assertNotIn("Door position", markup)
            self.assertNotIn("Occupancy", markup)
            app.button(key="back_to_rooms").click().run()
            self.assertFalse(app.exception)
            self.assertIsNone(app.session_state["active_room"])
            self.assertEqual(len(app.get("plotly_chart")), 0)

    def test_overview_has_two_aligned_rows_and_click_targets(self) -> None:
        app = self.make_app()
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertEqual(markup.count('class="room-row-grid"'), 2)
        self.assertEqual(markup.count('class="room-row-grid room-table-head"'), 1)
        self.assertNotIn('class="room-readings"', markup)
        self.assertEqual(app.button(key="open_0020").label, "Open Office details")
        self.assertEqual(app.button(key="open_0036").label, "Open Study Room details")

    def test_navigation_does_not_move_scenario_to_another_room(self) -> None:
        app = self.make_app()
        app.button(key="open_0020").click().run()
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("No sustained VOC response", markup)
        self.assertNotIn("Expected index: 162", markup)
        self.assertEqual(app.selectbox(key="preview_room").value, "0036")
        app.button(key="back_to_rooms").click().run()
        app.button(key="open_0036").click().run()
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("Expected index: 162", markup)
        self.assertFalse(app.exception)

    def test_overview_and_detail_use_same_temperature_badge(self) -> None:
        app = self.make_app()
        app.selectbox(key="preview_scenario").set_value("Warm room").run()
        overview = "".join(element.proto.body for element in app.get("html"))
        self.assertIn('style="color:#a35b09;background:#fff3df">Above guide</span>', overview)
        self.assertIn('style="color:#147d64;background:#e9f6f0">Within target</span>', overview)
        app.button(key="open_0036").click().run()
        detail = "".join(element.proto.body for element in app.get("html"))
        self.assertIn('style="color:#a35b09;background:#fff3df">Above selected guide</span>', detail)
        self.assertIn("review room settings", detail)

    def test_particle_card_separates_recent_and_daily_checks(self) -> None:
        app = self.make_app()
        app.selectbox(key="preview_scenario").set_value("24-hour particle elevation").run()
        app.button(key="open_0036").click().run()
        detail = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("Recent PM2.5:", detail)
        self.assertIn("No sustained rise", detail)
        self.assertIn("PM2.5 and PM10 above reference", detail)
        app.selectbox(key="preview_scenario").set_value("Insufficient history").run()
        detail = "".join(element.proto.body for element in app.get("html"))
        self.assertNotIn("No sustained rise", detail)
        self.assertIn("Not enough valid history for the 24-hour check.", detail)
        self.assertFalse(app.exception)

    def test_all_preview_controls_render_without_exception(self) -> None:
        app = self.make_app()
        for view in (None, "0036"):
            if view:
                app.button(key=f"open_{view}").click().run()
            for scenario in SCENARIOS:
                with self.subTest(scenario=scenario, view=view):
                    app.selectbox(key="preview_scenario").select(scenario).run()
                    self.assertFalse(app.exception)
        for profile in PROFILES:
            with self.subTest(profile=profile):
                app.radio(key="preview_profile").set_value(profile).run()
                self.assertFalse(app.exception)
        app.selectbox(key="preview_room").select("0020").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["active_room"], "0036")

    def test_temperature_guide_is_click_only_and_can_disable_comparison(self) -> None:
        app = self.make_app()
        self.assertNotIn("preview_profile", {widget.key for widget in app.selectbox})
        self.assertEqual(len(app.text_input), 0)
        self.assertEqual(len(app.get("popover")), 1)
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertIn('class="temperature-guide-label"', markup)
        guide = app.radio(key="preview_profile")
        self.assertFalse(guide.disabled)
        self.assertEqual(len(guide.options), 3)
        app.button(key="open_0036").click().run()
        app.radio(key="preview_trend").set_value("Temperature").run()
        app.radio(key="preview_profile").set_value("Guide not selected").run()
        self.assertFalse(app.exception)
        markup = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("Guide not selected", markup)
        self.assertIn("22.8", markup)
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertFalse(spec["layout"].get("shapes"))
        self.assertTrue(any("without comparing" in caption.value for caption in app.caption))

    def test_all_trend_measurements_render(self) -> None:
        app = self.make_app()
        app.button(key="open_0036").click().run()
        for metric in ("VOC", "Temperature", "Humidity", "Particles"):
            with self.subTest(metric=metric):
                app.radio(key="preview_trend").set_value(metric).run()
                self.assertFalse(app.exception)

    def test_graph_controls_and_caption_follow_the_selected_measurement(self) -> None:
        app = self.make_app()
        app.button(key="open_0036").click().run()
        self.assertEqual(tuple(app.radio(key="trend_range").options), ("2 hours", "24 hours", "7 days"))
        self.assertTrue(app.radio(key="trend_range").disabled)
        self.assertTrue(any("Purple marker" in caption.value for caption in app.caption))
        app.radio(key="preview_trend").set_value("Particles").run()
        self.assertFalse(any("Purple marker" in caption.value for caption in app.caption))
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertTrue(spec["layout"]["showlegend"])
        self.assertEqual(len(spec["data"]), 1)
        self.assertTrue(spec["layout"]["xaxis"]["fixedrange"])
        self.assertTrue(spec["layout"]["yaxis"]["fixedrange"])
        config = json.loads(app.get("plotly_chart")[0].proto.config)
        self.assertFalse(config["displayModeBar"])
        self.assertFalse(config["scrollZoom"])
        app.radio(key="preview_trend").set_value("VOC").run()
        app.selectbox(key="preview_scenario").select("Typical conditions").run()
        self.assertFalse(any("Purple marker" in caption.value for caption in app.caption))

    def test_outlook_is_one_point_fifteen_minutes_ahead(self) -> None:
        app = self.make_app()
        app.button(key="open_0036").click().run()
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        observations, outlook = spec["data"]
        self.assertEqual(len(outlook["x"]), 1)
        self.assertEqual(outlook["y"], [162.0])
        elapsed = datetime.fromisoformat(outlook["x"][0]) - datetime.fromisoformat(observations["x"][-1])
        self.assertEqual(elapsed.total_seconds(), 900)
        self.assertGreater(datetime.fromisoformat(spec["layout"]["xaxis"]["range"][1]),
                           datetime.fromisoformat(outlook["x"][0]))

    def test_stale_app_shows_warning_and_no_plot(self) -> None:
        app = self.make_app()
        app.selectbox(key="preview_scenario").select("Stale readings").run()
        overview = "".join(element.proto.body for element in app.get("html"))
        self.assertIn("Readings unavailable", overview)
        self.assertNotIn("Sustained response · decreasing", overview)
        app.button(key="open_0036").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.warning)
        self.assertEqual(len(app.get("plotly_chart")), 0)


if __name__ == "__main__":
    unittest.main()
