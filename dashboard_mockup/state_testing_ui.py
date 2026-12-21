from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard_mockup.room_states import ROOT, RoomStateService
from dashboard_mockup.validation_log import ValidationSession


@st.cache_resource
def state_service():
    return RoomStateService()


def render_state_testing(history, store, now):
    enabled = st.checkbox("Show experimental model comparison · 0036 only", key="state_testing_enabled")
    if not enabled:
        if st.session_state.get("validation_session"):
            st.info("Recording is paused while this comparison is hidden. Reopen it to continue or end the session.")
        return
    st.markdown("### Door and occupancy · research comparison")
    st.caption("These are alternative frozen recipes, not verified room states. The ordinary room-state cards remain unconnected. "
               "No score is a calibrated confidence. Background models need prior-day context. Refits include earlier labelled sessions; recording does not retrain models.")
    try:
        with st.spinner("Preparing causal room-state inputs from recent history…"):
            history = store.get("0036", 168, now)
            service = state_service()
            session = st.session_state.get("validation_session")
            timestamps = None
            if session and not session.stopped and session.last_timestamp is not None:
                timestamps = history.frame.index[history.frame.index > session.last_timestamp][-120:]
                if len(timestamps) == 0:
                    timestamps = None
            packets = service.predict(history, datetime.now(timezone.utc), timestamps)
        if packets:
            latest = packets[-1]
            st.table({"Task": [row["task"] for row in latest["rows"]],
                      "Candidate": [row["candidate"] for row in latest["rows"]],
                      "Estimate": [row["state"] for row in latest["rows"]],
                      "Availability": [row["reason"] or "Ready · experimental" for row in latest["rows"]]})
            source = latest["source_timestamp_utc"]
            st.caption(f"Latest input: {pd.Timestamp(source).tz_convert('Asia/Nicosia') if source else 'unavailable'}. "
                       "History is input context, not a mandatory wait after each door action. UI refreshes every60seconds; "
                       "new source rows are logged separately with their actual issue/delivery delay. Rapid changes remain valid tests.")
        if session and not session.stopped:
            session.record_predictions(packets, service)
            st.success("Recording active · " + session.path.relative_to(ROOT).as_posix())
            st.caption("Only while this page/comparison is active. Source gaps or delayed replays do not count as prompt live detection. "
                       "Unknown periods stay unknown. Keep a separate physical action note if you step away from this laptop.")
        else:
            st.info("Preview only: predictions are not yet saved. Start recording before changing the room state.")
            if st.button("Start new validation recording", key="start_state_recording"):
                session = ValidationSession.start(history, datetime.now(timezone.utc))
                session.record_predictions(packets, service)
                st.session_state["validation_session"] = session
                st.rerun()
        if session and not session.stopped:
            with st.form("state_observation"):
                st.markdown("**Record what you actually observe**")
                columns = st.columns(2)
                door = columns[0].radio("Observed door", ("Unknown", "Closed", "Open"), key="observed_door")
                occupancy = columns[1].radio("Observed occupancy", ("Unknown", "Occupied", "Empty"), key="observed_occupancy")
                current_time = st.checkbox("Use the time I submit this observation", value=True)
                local = datetime.now(ZoneInfo("Asia/Nicosia"))
                day = st.date_input("Observation date · Cyprus", value=local.date())
                clock = st.time_input("Observation time · Cyprus (used only when the checkbox above is off)", value=local.time().replace(tzinfo=None))
                confidence = st.radio("Timing evidence", ("Observed", "Recalled/approximate"), horizontal=True)
                held = st.checkbox("I confirm the PREVIOUS recorded states held until this observation", value=False)
                note = st.text_input("Optional context · brief exits, other people, timing uncertainty", max_chars=500)
                if st.form_submit_button("Save actual observation"):
                    submitted = datetime.now(timezone.utc)
                    observed = submitted if current_time else datetime.combine(day, clock, ZoneInfo("Asia/Nicosia"))
                    session.observe(door, occupancy, observed, submitted, confidence, held, note)
                    st.success("Observation saved separately from all old training labels.")
            if session.observations:
                st.caption("Latest recorded observation: " + str(session.observations[-1]))
            if st.button("End this recording", key="end_state_recording"):
                session.finish(datetime.now(timezone.utc))
                st.session_state.pop("validation_session", None)
                st.rerun()
    except Exception:
        st.warning("The experimental comparison or local recording could not complete. Existing archives are unchanged. "
                   "Check model preparation, source availability and the recording folder before treating any test as saved.")
