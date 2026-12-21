from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html import escape
from math import isfinite

import plotly.graph_objects as go
import streamlit as st

from dashboard_mockup.kios_data import (
    HISTORY_HOURS, LiveRoomView, RecentKiosStore, live_room_view, trend_values,
)
from dashboard_mockup.voc_forecast import attach_voc_forecast
from dashboard_mockup.door_display import update_door

from dashboard_mockup.demo_data import (
    DEMO_TIME,
    PM10_DAILY_REFERENCE,
    PM25_DAILY_REFERENCE,
    PROFILES,
    SCENARIOS,
    Condition,
    DemoRoom,
    apply_scenario,
    build_conditions,
    example_rooms,
    review_items,
)


ATTENTION_COLORS = ("#a35b09", "#fff3df")
COLORS = {
    "ok": ("#147d64", "#e9f6f0"),
    "attention": ATTENTION_COLORS,
    "cool": ATTENTION_COLORS,
    "warm": ATTENTION_COLORS,
    "neutral": ("#52647a", "#edf2f7"),
    "muted": ("#64748b", "#f0f3f7"),
}


def inject_css() -> None:
    st.html("""
        <style>
        .stApp { background: #f5f7fb; color: #172941; color-scheme: light;
            font-family: "Segoe UI", Arial, sans-serif; }
        [data-testid="stHeader"] { background: #f5f7fb; color: #233b57; }
        [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] { display: none !important; }
        .stApp button { background: #fff !important; color: #233b57 !important;
            border-color: #cbd5e1 !important; }
        .stApp button:hover { background: #edf3fb !important; border-color: #8ca9cd !important; }
        .stApp button:focus-visible { outline: 3px solid #356baf !important; outline-offset: 2px; }
        .stApp button svg { color: #233b57; }
        .stApp [data-baseweb="select"] > div { background: #fff !important; color: #233b57 !important;
            border-color: #cbd5e1 !important; }
        .stApp [data-baseweb="select"] input, .stApp [data-baseweb="select"] svg,
        .stApp [data-baseweb="select"] span { color: #233b57 !important; -webkit-text-fill-color: #233b57; }
        [data-baseweb="popover"], [role="listbox"], [role="option"] {
            background: #fff !important; color: #233b57 !important; }
        [data-baseweb="popover"] *, [role="listbox"] * { color: #233b57 !important; }
        [data-testid="stPopoverBody"] > div {
            background: #fff !important; color: #233b57 !important; color-scheme: light; }
        [role="option"][aria-selected="true"] { background: #e7eefb !important; }
        .st-key-temperature_guide_control { gap: .25rem; }
        .temperature-guide-label { display: flex; align-items: center; height: 24px;
            font-size: .875rem; line-height: 1.6; color: #233b57; }
        .st-key-temperature_guide_control [data-testid="stPopoverButton"] {
            justify-content: space-between; }
        .stApp [data-testid="stExpander"] { background: #fff; color: #233b57; border-color: #dce4ef; }
        .stApp [data-testid="stExpander"] summary { color: #233b57; }
        .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {
            color: #52647a !important; }
        .stApp [data-testid="stRadio"] label { color: #233b57; }
        .stApp [data-testid="stRadio"] [role="radiogroup"] { gap: .5rem 1rem; }
        .stApp [data-testid="stAlert"] { background: #fff3df; color: #714710; }
        .stApp [data-testid="stTable"] th, .stApp [data-testid="stTable"] td {
            background: #fff; color: #233b57; border-color: #dce4ef; }
        .block-container { max-width: 1480px; padding-top: 4.6rem; padding-bottom: 2rem; }
        [data-testid="stMainBlockContainer"] { padding-top: 4.6rem !important; }
        .masthead { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
        .eyebrow { font-size: .71rem; color: #64748b; font-weight: 800; letter-spacing: .12em;
            text-transform: uppercase; margin-bottom: .45rem; }
        .masthead h1 { font-size: 2rem; letter-spacing: -.05em; font-weight: 800;
            line-height: 1.15; margin: 0; padding: 0; color: #152942; }
        .subtitle { color: #63748a; font-size: .93rem; margin: .5rem 0 1.1rem; }
        .badge { display: inline-block; border-radius: 99px; padding: .28rem .65rem;
            background: #e7eefb; color: #335b9b; font-size: .69rem; font-weight: 800;
            letter-spacing: .04em; white-space: nowrap; }
        .section-heading { color: #1b304a; font-size: 1.03rem; font-weight: 800; margin: .9rem 0 .65rem; }
        .panel, .condition-card { background: #fff; border: 1px solid #e0e7f0;
            border-radius: 15px; box-shadow: 0 5px 18px rgba(27,48,74,.025); }
        .panel { padding: 1rem; margin-bottom: 1rem; }
        .st-key-room_overview { gap: 0; overflow-x: auto; background: #fff;
            border: 1px solid #dce4ef; border-radius: 12px; }
        .room-row-grid { display: grid; grid-template-columns: minmax(150px,1fr) 130px 130px
            minmax(150px,1.1fr) minmax(180px,1.15fr) 190px 85px 18px;
            align-items: center; gap: 14px; min-width: 1160px; padding: 1rem 1.1rem;
            box-sizing: border-box; }
        .room-row-grid > div:nth-child(2),
        .room-row-grid > div:nth-child(3),
        .room-row-grid > div:nth-child(4),
        .room-row-grid > div:nth-child(5) { text-align: center; }
        .room-table-head { background: #f0f4f9; color: #52647a; font-size: .7rem; font-weight: 750;
            padding-top: .75rem; padding-bottom: .75rem; }
        [class*="st-key-room_row_"] { position: relative; gap: 0; min-width: 1160px;
            background: #fff; border-top: 1px solid #e6ecf3; }
        [class*="st-key-room_row_"]:hover { background: #f1f6fd; }
        [class*="st-key-room_row_"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
            position: absolute; inset: 0; width: 100%; height: 100%; z-index: 1; }
        [class*="st-key-room_row_"] [data-testid="stButton"] { height: 100%; }
        [class*="st-key-room_row_"] [data-testid="stButton"] button {
            height: 100%; background: transparent !important; border: 0 !important;
            border-radius: 0; cursor: pointer; }
        [class*="st-key-room_row_"] [data-testid="stButton"] button p { opacity: 0; }
        [class*="st-key-room_row_"] [data-testid="stButton"] button:focus-visible {
            outline-offset: -3px; }
        .room-row-name { color: #19304e; font-weight: 800; font-size: .92rem; }
        .room-row-note { display: block; color: #52647a; font-size: .7rem; margin-top: .25rem; }
        .room-row-value { color: #19304e; font-weight: 750; font-size: 1rem; }
        .room-row-badge { margin-top: .2rem; }
        .room-row-badge .pill { padding: .12rem .35rem; }
        .room-row-state, .room-row-age { color: #52647a; font-size: .74rem; }
        .room-row-placeholder { padding-left: 50px; }
        .room-row-arrow { color: #356baf; font-size: 1.3rem; }
        .state-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: .65rem 0 1.25rem; }
        .state-item { border: 1px solid #e0e7f0; border-radius: 12px; background: #fff; padding: .9rem 1rem; }
        .state-item strong { display: block; color: #19304e; font-size: 1.75rem; font-weight: 750; margin: .4rem 0; }
        .pill { display: inline-block; padding: .25rem .55rem; border-radius: 7px;
            font-size: .68rem; font-weight: 750; line-height: 1.4; }
        .condition-card { padding: 1rem 1.1rem; min-height: 262px; margin-bottom: 1rem;
            border-top: 3px solid var(--accent); }
        .condition-label { color: #63748a; font-size: .79rem; font-weight: 750; }
        .reading { color: #19304e; font-size: 2.15rem; line-height: 1.2; font-weight: 800;
            letter-spacing: -.04em; margin: .65rem 0 .45rem; }
        .reading span { color: #7b8a9e; font-size: .87rem; font-weight: 500; letter-spacing: 0; }
        .condition-description { color: #51667f; font-size: .79rem; line-height: 1.5; margin-top: .55rem; }
        .condition-detail { color: #7a899b; font-size: .71rem; line-height: 1.5; margin-top: .4rem; }
        .outlook { background: #eff4fc; border-radius: 8px; padding: .6rem .7rem; margin-top: .7rem;
            color: #385e90; font-size: .75rem; line-height: 1.5; }
        .context-title { font-size: .86rem; font-weight: 800; margin-bottom: .5rem; color: #203854; }
        .context-text { color: #63768e; font-size: .77rem; line-height: 1.65; }
        .review-item { border-top: 1px solid #edf1f6; padding: .8rem 0; }
        .review-item:first-of-type { border-top: none; }
        .review-item strong { color: #865218; font-size: .8rem; }
        .context-kv { display: flex; justify-content: space-between; gap: .5rem;
            padding: .45rem 0; border-top: 1px solid #edf1f6; color: #65768c; font-size: .76rem; }
        .context-kv b { color: #263d58; }
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] { color: #233b57; }
        @media (max-width: 760px) {
            .masthead { flex-direction: column; }
            .masthead h1 { font-size: 1.7rem; }
            .condition-card { min-height: 225px; }
            .block-container { padding-top: 4.3rem; }
            .state-grid { grid-template-columns: 1fr; }
        }
        </style>
    """)


def pill(label: str, tone: str) -> str:
    color, background = COLORS[tone]
    return f'<span class="pill" style="color:{color};background:{background}">{escape(label)}</span>'


def open_room(board_id: str | None) -> None:
    st.session_state["active_room"] = board_id


def reset_history_range() -> None:
    st.session_state["trend_range"] = "2 hours"


def render_preview_controls(mode: str) -> None:
    rooms = example_rooms()
    names = {room.board_id: room.name for room in rooms}
    with st.expander("Data & preview settings", expanded=False):
        st.radio("Data source", ("Live KIOS", "Demo"), horizontal=True, key="data_mode", on_change=reset_history_range)
        st.caption("Live KIOS uses read-only requests and a temporary server-memory cache, not the saved research archives. "
                   "It refreshes while this page is open. VOC forecasts and the Study Room door estimate are experimental.")
        if mode == "Demo":
            st.caption("Demo values, ages, sustained-condition flags and outlooks are synthetic. "
                       "Fixed clock: 7 December 2026, 14:30 Cyprus time.")
        columns = st.columns(3)
        with columns[0]:
            st.selectbox("Apply scenario to", list(names), format_func=names.get, key="preview_room", disabled=mode != "Demo")
        with columns[1]:
            st.selectbox("Preview scenario", SCENARIOS, key="preview_scenario", disabled=mode != "Demo")
        with columns[2]:
            guide_labels = {
                "Heating guide": "Heating guide (20–24 °C)",
                "Cooling guide": "Cooling guide (23–26 °C)",
                "Guide not selected": "Readings only (no guide)",
            }
            with st.container(key="temperature_guide_control"):
                st.html('<div class="temperature-guide-label">Temperature guide</div>')
                with st.popover(guide_labels[st.session_state["preview_profile"]], use_container_width=True):
                    st.radio("Temperature comparison", list(PROFILES), format_func=guide_labels.get,
                             key="preview_profile", label_visibility="collapsed")
        st.caption("Scenarios only affect Demo mode. The selected temperature guide applies to both rooms; it is not "
                   "detected HVAC mode or an automatic seasonal setting. Readings only keeps the temperature visible "
                   "without comparing it with either guide. Room names are placeholders. "
                   "These are per-session controls, not protected operator settings.")


def render_header(room: DemoRoom | None = None, mode: str = "Demo") -> None:
    title = room.name if room else "Campus rooms"
    subtitle = room.description if room else "Room conditions at a glance. Choose a room to explore more."
    st.html('<div class="masthead"><div><div class="eyebrow">Smart university · environmental monitor</div>'
            f'<h1>{escape(title)}</h1><div class="subtitle">{escape(subtitle)}</div>'
            f'</div><span class="badge">{"Demo data" if mode == "Demo" else "Source: KIOS"}</span></div>')


def render_room_row(room: DemoRoom, profile: str, view: LiveRoomView | None = None) -> None:
    conditions = view.conditions if view is not None else build_conditions(room, profile)
    age = room.observed_age_seconds
    freshness = f"{age // 60} min ago" if age >= 60 else f"{age} sec ago"
    if age >= 10**9:
        freshness = "Unavailable"
    status = "Readings unavailable" if room.stale else room.description
    cells = [f'<div><span class="room-row-name">{escape(room.name)}</span>'
             f'<span class="room-row-note">{escape(status)}</span></div>']
    for key in ("temperature", "humidity"):
        condition = conditions[key]
        short_status = {"Within selected guide": "Within guide", "Within preferred target": "Within target",
                        "Above selected guide": "Above guide", "Below selected guide": "Below guide",
                        "Guide not selected": "No guide", "Above preferred target": "Above target"}.get(
            condition.status, condition.status
        )
        cells.append(f'<div><span class="room-row-value">{escape(condition.value)} {escape(condition.unit)}</span>'
                     f'<div class="room-row-badge">{pill(short_status, condition.tone)}</div></div>')
    for key in ("particles", "voc"):
        condition = conditions[key]
        summary = condition.status
        if key == "voc" and room.voc_active and not room.stale and condition.tone != "muted":
            summary = f"Sustained response · {room.voc_direction.lower()}"
        cells.append(f'<div>{pill(summary, condition.tone)}</div>')
    door = door_label_html() if view is not None and room.board_id == "0036" else "—"
    door_style = "room-row-state" if door in ("Unavailable", "—") else "room-row-value"
    if door == "—":
        door_style += " room-row-placeholder"
    cells.extend((f'<div class="{door_style}">{door}</div>',
                  f'<div class="room-row-age">{escape(freshness)}</div>',
                  '<div class="room-row-arrow" aria-hidden="true">›</div>'))
    with st.container(key=f"room_row_{room.board_id}"):
        st.html(f'<div class="room-row-grid">{"".join(cells)}</div>')
        st.button(f"Open {room.name} details", key=f"open_{room.board_id}", on_click=open_room,
                  args=(room.board_id,), use_container_width=True)


def render_room_overview(rooms: list[DemoRoom], profile: str, views: dict | None = None) -> None:
    with st.container(key="room_overview"):
        headings = ("Room", "Temperature", "Humidity", "Particles", "VOC response", "Door · Experimental", "Updated", "")
        st.html('<div class="room-row-grid room-table-head">' +
                "".join(f'<div>{heading}</div>' for heading in headings) + '</div>')
        for room in rooms:
            render_room_row(room, profile, views.get(room.board_id) if views else None)


def refresh_door(history):
    previous = st.session_state.get("door_display")
    try:
        from dashboard_mockup.state_testing_ui import state_service
        packet = state_service().dashboard_door(history, datetime.now(timezone.utc))
        current = update_door(previous, packet)
    except Exception:
        current = None
    st.session_state["door_display"] = current


def door_label_html():
    display = st.session_state.get("door_display")
    return f'<span style="font-weight:400">Estimated:</span> {escape(display.state)}' if display else "Unavailable"


def render_door():
    st.html('<div class="state-item"><div class="condition-label">Door position · Experimental</div>'
            f'<strong>{door_label_html()}</strong>'
            '<div class="context-text">Estimated from environmental readings. May be delayed or incorrect. '
            'Changes require two consecutive updates with new readings.</div></div>')


def particle_check_details(room: DemoRoom, view: LiveRoomView | None) -> str:
    recent_ready = view.particle_recent_ready if view is not None else room.history_minutes >= 1444
    if room.stale or not (recent_ready or room.particle_rise):
        recent_label, recent_tone = "Unavailable", "muted"
    elif room.particle_rise:
        recent_label, recent_tone = "Sustained rise", "attention"
    else:
        recent_label, recent_tone = "No sustained rise", "ok"

    daily_label, daily_tone = "Unavailable", "muted"
    daily_detail = "Not enough valid history for the 24-hour check."
    if room.stale:
        daily_detail = "Current assessment withheld because readings are stale or unavailable."
    elif room.particle_history_ready:
        comparisons = (
            ("PM2.5", room.pm25_24h, PM25_DAILY_REFERENCE),
            ("PM10", room.pm10_24h, PM10_DAILY_REFERENCE),
        )
        above = [name for name, value, reference in comparisons if value > reference]
        if above:
            daily_label, daily_tone = f"{' and '.join(above)} above reference", "attention"
        else:
            daily_label, daily_tone = "Neither above reference", "ok"
        daily_detail = " · ".join(f"{name}: {value:.1f} (reference {reference})"
                                  for name, value, reference in comparisons) + " µg/m³"

    return (f'<div class="condition-description"><b>Recent PM2.5:</b> {pill(recent_label, recent_tone)}</div>'
            f'<div class="condition-description"><b>24-hour particles:</b> {pill(daily_label, daily_tone)}</div>'
            f'<div class="condition-detail">{escape(daily_detail)}</div>')


def render_condition(condition: Condition, particle_details: str = "") -> None:
    color, _ = COLORS[condition.tone]
    outlook = (
        f'<div class="outlook"><b>15-MINUTE OUTLOOK · EXPERIMENTAL</b><br>{escape(condition.outlook)}</div>'
        if condition.outlook else ""
    )
    summary = particle_details or (
        f'{pill(condition.status, condition.tone)}'
        f'<div class="condition-description">{escape(condition.description)}</div>'
        f'<div class="condition-detail">{escape(condition.detail)}</div>'
    )
    st.html(f'<div class="condition-card" style="--accent:{color}">'
            f'<div class="condition-label">{escape(condition.title)} · SEN55</div>'
            f'<div class="reading">{escape(condition.value)} <span>{escape(condition.unit)}</span></div>'
            f'{summary}{outlook}</div>')


def render_context(room: DemoRoom, conditions: dict[str, Condition], view: LiveRoomView | None = None) -> None:
    items = review_items(conditions)
    if room.stale:
        review_body = '<div class="context-text">Current condition assessment is unavailable. '
        review_body += 'Check the data connection before interpreting room conditions.</div>'
    elif items:
        review_body = "".join(
            f'<div class="review-item"><strong>{escape(item.title)}</strong>'
            f'<div class="context-text">{escape(item.action)}</div></div>' for item in items
        )
    else:
        review_body = '<div class="context-text">No sustained changes currently flagged by these checks. '
        review_body += 'This does not assess every aspect of air quality or comfort.</div>'
    st.html('<div class="panel"><div class="context-title">Suggested checks</div>' + review_body + '</div>')
    nox_note = "near its reference" if room.nox <= 1 else "above its reference"
    nox = "Unavailable" if room.stale or not isfinite(room.nox) else f"{room.nox:.0f} index · {nox_note}"
    source_time = view.observed_at.tz_convert("Asia/Nicosia") if view is not None and view.observed_at is not None else None
    if view is None:
        source_time = DEMO_TIME - timedelta(seconds=room.observed_age_seconds)
    timestamp = source_time.strftime("%d %b, %H:%M:%S") if source_time is not None else "Unavailable"
    st.html('<div class="panel"><div class="context-title">Data & secondary signals</div>'
            '<div class="context-kv"><span>Source</span><b>SEN55</b></div>'
            f'<div class="context-kv"><span>Device ID</span><b>{room.board_id}</b></div>'
            f'<div class="context-kv"><span>Last upload · Cyprus</span><b>{timestamp}</b></div>'
            f'<div class="context-kv"><span>NOx</span><b>{escape(nox)}</b></div>'
            '<div class="context-text">NOx uses a different gas response and a reference near 1. '
            'VOC uses an adaptive reference around 100; the indices are not concentrations.</div></div>')


def example_series(room: DemoRoom, metric: str) -> list[float]:
    end = {"VOC index": room.voc, "Temperature": room.temperature,
           "Humidity": room.humidity, "PM2.5": room.pm25}[metric]
    if metric == "VOC index" and room.voc_active:
        return [101, 100, 103, 105, 107, 110, 117, 130, 152, 187, 222, 251,
                264, 258, 251, 243, 234, 224, 214, 204, 195, 188, 186, end]
    if metric == "Humidity" and room.humidity_confirmed:
        return [48, 49, 50, 52, 54, 57, 59, 61, 62, 63, 64, 64,
                64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, end]
    if metric == "PM2.5" and room.particle_rise:
        return [2, 2, 2.1, 2.2, 2, 2.1, 2.4, 3, 5, 9, 15, 20,
                25, 30, 34, 33, 32, 31, 30, 29, 28, 28, 28, end]
    amplitude = {"VOC index": 2.0, "Temperature": 0.1, "Humidity": 0.4, "PM2.5": 0.2}[metric]
    pattern = [-1, 0, 1, 0, -0.5, 0.5]
    return [round(end + pattern[index % len(pattern)] * amplitude, 2) for index in range(23)] + [end]


def render_trend(room: DemoRoom, profile: str, view: LiveRoomView | None = None, now: datetime | None = None) -> None:
    with st.expander("Trends", expanded=False):
        metric = st.radio("Trend measurement", ("Temperature", "Humidity", "Particles", "VOC"), index=3,
                          horizontal=True, key="preview_trend")
        period = st.radio("History range", tuple(HISTORY_HOURS), horizontal=True, key="trend_range", disabled=view is None)
        hours = HISTORY_HOURS[period]
        if room.stale and view is None:
            st.warning("Current trend unavailable: readings are stale. Last-known values are listed in the reading details.")
            return
        if view is None:
            end_time = DEMO_TIME
            hours = 2
            count = min(24, max(2, room.history_minutes // 5 + 1))
            times = [DEMO_TIME - timedelta(minutes=5 * offset) for offset in reversed(range(count))]
            values = example_series(room, {"VOC": "VOC index", "Particles": "PM2.5"}.get(metric, metric))[-count:]
        else:
            end_time = now.astimezone(DEMO_TIME.tzinfo)
            signal = trend_values(view.minutes, metric, hours, now)
            if signal.dropna().empty:
                st.info("No valid readings are available in this period. Missing history is not filled with demo values.")
                return
            times, values = list(signal.index.to_pydatetime()), [None if not isfinite(value) else value for value in signal]
            if room.stale:
                st.warning("Historical readings only: the latest upload is stale. No current forecast is shown.")
        has_forecast = (metric == "VOC" and not room.stale and room.voc_forecast is not None
                        and room.history_minutes >= 31 and (view is None or view.forecast is not None))
        forecast_origin = view.forecast.origin.tz_convert("Asia/Nicosia") if has_forecast and view is not None else DEMO_TIME
        forecast_target = forecast_origin + timedelta(minutes=15)
        if has_forecast and view is not None and times[-1] < forecast_origin:
            times.append(forecast_origin.to_pydatetime())
            values.append(view.forecast.current)
        figure = go.Figure(go.Scatter(x=times, y=values, mode="lines", connectgaps=False,
                                     name="Demo five-minute values" if view is None else "Recorded five-minute means",
                                     line={"color": "#356baf", "width": 3}))
        if metric == "VOC":
            figure.add_hline(y=150, line_dash="dot", line_color="#b38340", annotation_text="Relative response boundary · 150")
            if has_forecast:
                figure.add_trace(go.Scatter(x=[forecast_target], y=[room.voc_forecast],
                                           mode="markers", name="Experimental +15 min estimate",
                                           cliponaxis=False,
                                           hovertemplate="%{x|%d %b %H:%M}<br>Estimated five-minute mean: %{y:.1f}<extra>Experimental VOC forecast</extra>",
                                           marker={"color": "#9254ad", "size": 12, "symbol": "diamond"}))
                figure.add_vrect(x0=forecast_origin, x1=forecast_target,
                                 fillcolor="#eff1fb", opacity=0.5, line_width=0, layer="below")
        elif metric == "Temperature" and PROFILES[profile] is not None:
            lower, upper = PROFILES[profile]
            figure.add_hrect(y0=lower, y1=upper, fillcolor="#e9f6f0", opacity=0.4, line_width=0, layer="below")
        units = {"VOC": "VOC index", "Temperature": "°C", "Humidity": "% RH", "Particles": "PM2.5 · µg/m³"}
        plot_end = end_time
        if has_forecast:
            plot_end = max(end_time, forecast_target) + timedelta(seconds=(hours * 3600 + 15 * 60) * .04)
        figure.update_layout(height=320, margin={"l": 45, "r": 25, "t": 50, "b": 60},
                             paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font={"color": "#334b68"},
                             xaxis={"title": {"text": "Cyprus time", "standoff": 14}, "fixedrange": True, "automargin": True,
                                    "range": [end_time - timedelta(hours=hours), plot_end],
                                    "tickformat": "%d %b<br>%H:%M" if hours > 2 else "%H:%M", "gridcolor": "#edf1f6"},
                             yaxis={"title": {"text": units[metric], "standoff": 12}, "fixedrange": True,
                                    "automargin": True, "gridcolor": "#edf1f6"}, dragmode=False,
                             showlegend=True, legend={"orientation": "h", "y": 1.2}, hovermode="x unified")
        st.plotly_chart(figure, use_container_width=True, theme=None,
                        config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False})
        if has_forecast:
            if view is None:
                st.caption("Purple marker: estimated average VOC index for the five-minute period ending 15 minutes from now. "
                           "Shading marks the future period. This is a demo estimate, not model output.")
            else:
                start = forecast_target - timedelta(minutes=5)
                st.caption(f"Purple marker: saved room-specific model estimate for the average during {start:%d %b %H:%M}–"
                           f"{forecast_target:%d %b %H:%M} Cyprus time, issued from readings available at {forecast_origin:%d %b %H:%M}. "
                           "Shading marks the forecast horizon, not a predicted path or uncertainty band. Experimental, not a safety assessment.")
        elif metric == "VOC" and view is not None:
            st.caption(view.conditions["voc"].outlook or "Forecast unavailable for the current readings.")
        if view is None:
            st.caption("Demo history covers about two hours; longer ranges are available in Live KIOS mode.")
        else:
            st.caption("Each point on the blue line averages the previous five minutes. Points are shown every " +
                       ("30 minutes" if hours > 24 else "five minutes") +
                       ". Gaps indicate missing or invalid data. Brief changes between points may not appear.")


def render_definitions(room: DemoRoom, view: LiveRoomView | None = None, raw_values=None) -> None:
    with st.expander("Reading details & reference guides", expanded=False):
        st.markdown("**SEN55 only on the main cards.** BME is not averaged in or silently used as a fallback. "
                    "Absolute ambient calibration and sensor placement still need care.")
        st.markdown("**Temperature:** operator-selected heating 20–24 °C or cooling 23–26 °C guide. "
                    "These approximate seated-work references are not Cyprus legal limits or a full comfort assessment.")
        st.markdown("**Humidity:** 30–60% RH monitoring band, with 30–50% preferred where feasible. "
                    "A value between 50 and 60% is informational, not automatically an alert.")
        st.markdown("**Particles:** the 15 µg/m³ PM2.5 and 45 µg/m³ PM10 references apply to 24-hour means, "
                    "not individual readings. PM size fractions overlap and are not added together.")
        st.markdown("**VOC:** 150 is a manufacturer-informed example response boundary. It is not a health threshold. "
                    "The index adapts, so a decline does not prove pollutant removal. The model outlook is experimental.")
        if view is None:
            st.markdown("**Scripted confirmation:** scenarios carry example sustained-condition flags. This mockup does not "
                    "execute live duration detection, a historical anomaly detector or forecast models. Candidate confirmation "
                    "times are about 15 minutes for temperature, 30 for humidity and 10 for VOC/particle responses. "
                        "These are project settings, not requirements from the references.")
        else:
            st.markdown("**Recorded conditions:** cards use covered trailing five-minute means. Duration checks use the "
                        "existing research recipes: 15 minute checks for temperature, 30 for humidity, 10 for VOC/particle responses, "
                        "with separate clearing rules. These are provisional engineering rules, not trained classifiers. "
                        "VOC/NOx are conservatively withheld for one/six hours after a detected restart, long gap, or the start "
                        "of available context. Particle-rise context uses a covered preceding day. No seasonal background model runs.")
        st.markdown("**Availability:** an observation older than two minutes suppresses current assessments. "
                    "A 24-hour estimate needs a full span and at least 95% coverage; forecasting needs about 31 continuous "
                    "minute bins. Live data is read-only and memory-cached, not automatically archived. Missing history is never "
                    "invented. Live VOC forecasts use each room's frozen boosting model, without retraining. Only that room's "
                    "VOC history and known Cyprus target-clock time are inputs. It estimates the five-minute mean ending "
                    "15 minutes after the latest completed minute. Predictions do not change the measured current-condition status. "
                    "The +/-5 index direction margin is descriptive; 150/130 are relative response/clearing boundaries, not health limits. "
                    "One endpoint estimate does not confirm sustained recovery or implement the research trial's three-origin warning rule.")
        if view is not None and room.board_id == "0036":
            st.markdown("**Door position:** The first estimate appears immediately. A change requires two consecutive "
                        "updates with new readings. If estimates alternate, the previous state remains displayed. "
                        "The model uses environmental readings, not a door sensor.")
        label = "Last-known values — not current" if room.stale else "Latest uploaded values" if view is not None else "Measurement details"
        st.markdown(f"**{label}**")
        values = [room.temperature, room.humidity, room.pm25, room.pm10, room.voc, room.nox]
        if raw_values is not None:
            values = [float(raw_values[field]) for field in ("SEN_T", "SEN_H", "PM2.5", "PM10", "VOC", "NOx")]
        formatted = [f"{value:.2f} {unit}" if isfinite(value) else "Unavailable"
                     for value, unit in zip(values, ("°C", "% RH", "µg/m³", "µg/m³", "index", "index"))]
        st.table({"Measurement": ["SEN_T", "SEN_H", "PM2.5", "PM10", "VOC", "NOx"],
                  "Value": formatted})
        if view is not None:
            st.caption("Raw uploaded values are distinct from the smoothed cards. Invalid values are excluded from condition checks.")
        st.markdown("References: [office comfort research](https://doi.org/10.1016/j.enbuild.2020.110270), "
                    "[EPA school/commercial moisture guidance](https://www.epa.gov/mold/mold-remediation-schools-and-commercial-buildings-guide-chapter-2), "
                    "[WHO averaging-period table](https://www.who.int/teams/environment-climate-change-and-health/air-quality-and-health/health-impacts/types-of-pollutants), "
                    "[Sensirion VOC explanation](https://sensirion.com/media/documents/02232963/6294E043/Info_Note_VOC_Index.pdf). "
                    "The project source register records access and applicability limits.")


@st.cache_resource
def recent_store() -> RecentKiosStore:
    return RecentKiosStore()


@st.fragment(run_every="60s")
def render_app_body() -> None:
    for key, default in (("active_room", None), ("preview_room", "0036"),
                         ("preview_profile", "Heating guide"), ("preview_scenario", "VOC response"), ("data_mode", "Live KIOS")):
        st.session_state.setdefault(key, default)
    profile = st.session_state["preview_profile"]
    mode = st.session_state["data_mode"]
    now = datetime.now(timezone.utc)
    views, histories = {}, {}
    if mode == "Live KIOS":
        hours = HISTORY_HOURS.get(st.session_state.get("trend_range", "2 hours"), 2)
        with st.spinner("Reading recent KIOS history…"):
            for room in example_rooms():
                if st.session_state["active_room"] not in (None, room.board_id):
                    continue
                needs_door = room.board_id == "0036"
                history = recent_store().get(room.board_id, 168 if needs_door else hours, now)
                histories[room.board_id] = history
                views[room.board_id] = attach_voc_forecast(live_room_view(history, profile, now), now)
        rooms = [view.room for view in views.values()]
    else:
        rooms = [apply_scenario(room, st.session_state["preview_scenario"])
                 if room.board_id == st.session_state["preview_room"] else room for room in example_rooms()]
    selected_room = next((room for room in rooms if room.board_id == st.session_state["active_room"]), None)
    if mode == "Live KIOS" and (selected_room is None or selected_room.board_id == "0036"):
        refresh_door(histories["0036"])
    else:
        st.session_state.pop("door_display", None)
    if selected_room is None:
        render_header(mode=mode)
        render_room_overview(rooms, profile, views)
    else:
        st.button("← Back to rooms", key="back_to_rooms", on_click=open_room, args=(None,))
        render_header(selected_room, mode)
        if selected_room.stale:
            st.warning("Readings are stale. Current room conditions and outlooks are unavailable.")
        if mode == "Live KIOS" and selected_room.board_id == "0036":
            render_door()
        view = views.get(selected_room.board_id)
        conditions = view.conditions if view is not None else build_conditions(selected_room, profile)
        left, right = st.columns([2.15, 1], gap="large")
        with left:
            st.html('<div class="section-heading">Environmental conditions</div>')
            columns = st.columns(2, gap="medium")
            for index, (key, condition) in enumerate(conditions.items()):
                with columns[index % 2]:
                    details = particle_check_details(selected_room, view) if key == "particles" else ""
                    render_condition(condition, details)
        with right:
            render_context(selected_room, conditions, view)
        render_trend(selected_room, profile, view, now)
        raw = histories[selected_room.board_id].frame.iloc[-1] if view is not None and not histories[selected_room.board_id].frame.empty else None
        render_definitions(selected_room, view, raw)
    if mode == "Live KIOS":
        for room in rooms:
            history = histories[room.board_id]
            if history.error:
                st.warning(f"{room.name}: {history.error} Any retained readings keep their original timestamps.")
        st.button("Refresh readings", key="refresh_live", help="KIOS requests are limited to once per 30 seconds per room.")
        st.caption("Refreshes every 60 seconds while this page is open. Temporary cache only—not a backup or an always-on collector.")
    st.divider()
    render_preview_controls(mode)


def main() -> None:
    st.set_page_config(page_title="Campus Rooms", page_icon="🏫", layout="wide")
    inject_css()
    render_app_body()


if __name__ == "__main__":
    main()
