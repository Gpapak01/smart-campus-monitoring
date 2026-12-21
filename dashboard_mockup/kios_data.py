from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from threading import RLock

import pandas as pd
import requests

from dashboard_mockup.demo_data import Condition, DemoRoom, PROFILES, build_conditions, example_rooms
from dashboard_mockup.voc_forecast import VocForecast
from download_experiment_data import BASE_URL, CHANNELS, SENSOR_FIELDS, validate_day
from review_dashboard_indicators import CHANNELS as NUMERIC_FIELDS
from review_dashboard_indicators import build_rule, detect_runs, five_minute, minute_frame


ROOT = Path(__file__).resolve().parents[1]
HISTORY_HOURS = {"2 hours": 2, "24 hours": 24, "7 days": 168}
METRICS = {"Temperature": "SEN_T", "Humidity": "SEN_H", "Particles": "PM2.5", "VOC": "VOC"}


class KiosError(RuntimeError):
    pass


def read_dashboard_key(board_id: str) -> str:
    if board_id not in CHANNELS:
        raise KiosError("Unsupported room.")
    name = f"KIOS_NODE_{board_id}_READ_KEY"
    key = os.environ.get(name, "").strip()
    if key:
        return key
    try:
        lines = (ROOT / "KIOS_KEYS.local.env").read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        raise KiosError("KIOS read credentials are not configured on this server.") from None
    for line in lines:
        setting, separator, value = line.partition("=")
        if separator and setting.strip() == name:
            key = value.strip().strip("\"'")
            if key:
                return key
    raise KiosError("KIOS read credentials are not configured for this room.")


class KiosClient:
    def request(self, board_id: str, parameters: dict) -> dict:
        key = read_dashboard_key(board_id)
        try:
            response = requests.get(BASE_URL, params={"api_key": key, **parameters}, timeout=(5, 20))
            if response.status_code != 200:
                raise KiosError(f"KIOS returned HTTP {response.status_code}.")
            return response.json()
        except (requests.RequestException, ValueError):
            raise KiosError("KIOS could not be reached or returned invalid data.") from None

    def daily(self, board_id: str, day) -> list[dict]:
        end = day + timedelta(days=1)
        payload = self.request(board_id, {"start": day.isoformat(), "end": end.isoformat()})
        try:
            rows, _ = validate_day(payload, day, end, board_id, CHANNELS[board_id]["channel_id"])
        except (ValueError, TypeError, KeyError):
            raise KiosError("KIOS returned an unexpected channel, date range or telemetry format.") from None
        return rows

    def latest(self, board_id: str, now: datetime) -> list[dict]:
        payload = self.request(board_id, {"results": 120})
        try:
            rows, _ = validate_day(payload, now.date() - timedelta(days=8), now.date() + timedelta(days=1),
                                   board_id, CHANNELS[board_id]["channel_id"])
        except (ValueError, TypeError, KeyError):
            raise KiosError("KIOS returned an unexpected recent-data response.") from None
        return rows


@dataclass
class CachedHistory:
    rows: dict[str, dict] = field(default_factory=dict)
    frame: pd.DataFrame | None = None
    cutoff: datetime | None = None
    loaded_days: set = field(default_factory=set)
    attempted_at: datetime | None = None
    fetched_at: datetime | None = None
    error: str | None = None


@dataclass(frozen=True)
class HistoryResult:
    board_id: str
    frame: pd.DataFrame
    fetched_at: datetime | None
    error: str | None


class RecentKiosStore:
    def __init__(self, client=None):
        self.client = client if client is not None else KiosClient()
        self.cache: dict[str, CachedHistory] = {}
        self.lock = RLock()

    def get(self, board_id: str, hours: int, now: datetime) -> HistoryResult:
        if board_id not in CHANNELS or hours not in HISTORY_HOURS.values() or now.utcoffset() is None:
            raise ValueError("Unsupported room, history range or clock.")
        now = now.astimezone(timezone.utc)
        with self.lock:
            entry = self.cache.setdefault(board_id, CachedHistory())
            start = (now - timedelta(hours=max(26, hours))).date()
            days = {start + timedelta(days=offset) for offset in range((now.date() - start).days + 1)}
            retry_ready = entry.attempted_at is None or (now - entry.attempted_at).total_seconds() >= 30
            if retry_ready or (days - entry.loaded_days and entry.error is None):
                entry.attempted_at = now
                try:
                    latest = self.client.latest(board_id, now) if entry.rows and retry_ready else []
                    missing = days - entry.loaded_days
                    if latest:
                        newest = max(entry.rows)
                        if min(row["created_at"] for row in latest) > newest:
                            gap_start = pd.Timestamp(newest).date()
                            missing |= {day for day in days if day >= gap_start}
                    for day in sorted(missing):
                        self._merge(entry, self.client.daily(board_id, day), now)
                        entry.loaded_days.add(day)
                    self._merge(entry, latest, now)
                    entry.fetched_at = now
                    entry.error = None
                except KiosError as error:
                    entry.error = str(error)
                except Exception:
                    entry.error = "Recent KIOS data could not be validated."
            cutoff = datetime.combine((now - timedelta(days=7)).date(), time.min, tzinfo=timezone.utc)
            if entry.cutoff != cutoff or entry.frame is None:
                entry.rows = {stamp: row for stamp, row in entry.rows.items() if pd.Timestamp(stamp) >= cutoff}
                entry.loaded_days = {day for day in entry.loaded_days if day >= cutoff.date()}
                entry.cutoff = cutoff
                entry.frame = None
            if entry.frame is None:
                entry.frame = readings_frame(list(entry.rows.values()))
            return HistoryResult(board_id, entry.frame.copy(), entry.fetched_at, entry.error)

    @staticmethod
    def _merge(entry: CachedHistory, rows: list[dict], now: datetime) -> None:
        for row in rows:
            stamp = row["created_at"]
            if pd.Timestamp(stamp) > now + timedelta(seconds=60):
                raise KiosError("KIOS returned future-dated observations.")
            reduced = {name: row.get(name) for name in ["created_at", *SENSOR_FIELDS]}
            if stamp in entry.rows and entry.rows[stamp] != reduced:
                raise KiosError("KIOS returned conflicting observations at the same timestamp.")
            if stamp not in entry.rows:
                entry.frame = None
                entry.rows[stamp] = reduced


def readings_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=[*NUMERIC_FIELDS, "SEQ"], index=pd.DatetimeIndex([], tz="UTC"))
    frame = pd.DataFrame(rows)
    frame.index = pd.to_datetime(frame.created_at, utc=True, errors="raise")
    for column in [*NUMERIC_FIELDS, "SEQ"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return frame[[*NUMERIC_FIELDS, "SEQ"]].sort_index().copy()


@dataclass(frozen=True)
class LiveRoomView:
    room: DemoRoom
    conditions: dict[str, Condition]
    minutes: pd.DataFrame
    observed_at: pd.Timestamp | None
    error: str | None
    forecast: VocForecast | None = None
    particle_recent_ready: bool = False


def sustained(frame: pd.DataFrame, metric: str, kind: str, threshold: float, recovery: float,
              dwell: int, clear: int) -> bool:
    signal, trigger, release, _, _ = build_rule(frame, {"metric": metric, "kind": kind,
                                                      "threshold": threshold, "recovery": recovery})
    state, _ = detect_runs(signal, trigger, release, dwell, clear)
    return bool(not state.empty and state.iloc[-1] == 1)


def live_room_view(result: HistoryResult, profile: str, now: datetime) -> LiveRoomView:
    base = next(room for room in example_rooms() if room.board_id == result.board_id)
    observed = result.frame.index.max() if not result.frame.empty else None
    age = max(0, math.ceil((pd.Timestamp(now) - observed).total_seconds())) if observed is not None else 10**9
    if result.frame.empty:
        room = replace(base, observed_age_seconds=age, temperature=float("nan"), humidity=float("nan"),
                       voc=float("nan"), nox=float("nan"), pm25=float("nan"), pm10=float("nan"),
                       pm25_24h=None, pm10_24h=None, history_minutes=0)
        return LiveRoomView(room, build_conditions(room, profile), pd.DataFrame(), None, result.error)
    minutes = minute_frame(result.frame)
    minutes = minutes.reindex(pd.date_range(minutes.index[0], pd.Timestamp(now).floor("min"), freq="min"))
    if minutes.empty:
        minutes = pd.DataFrame(index=pd.DatetimeIndex([pd.Timestamp(now).floor("min")]), columns=minutes.columns, dtype=float)
    values = {column: five_minute(minutes, column).iloc[-1] for column in
              ("SEN_T", "SEN_H", "VOC", "NOx", "PM2.5", "PM10")}
    daily = {}
    for metric in ("PM2.5", "PM10"):
        spec = {"metric": metric, "kind": "daily", "threshold": 15 if metric == "PM2.5" else 45}
        daily_signal, *_ = build_rule(minutes, spec)
        value = daily_signal.iloc[-1]
        daily[metric] = float(value) if pd.notna(value) else None
    bounds = PROFILES[profile]
    temperature_confirmed = False
    if bounds is not None:
        temperature_confirmed = (
            sustained(minutes, "SEN_T", "above", bounds[1], bounds[1] - .5, 15, 15)
            or sustained(minutes, "SEN_T", "below", bounds[0], bounds[0] + .5, 15, 15)
        )
    humidity_confirmed = (sustained(minutes, "SEN_H", "above", 60, 57, 30, 10)
                          or sustained(minutes, "SEN_H", "below", 30, 33, 30, 10))
    voc_active = sustained(minutes, "VOC", "above", 150, 130, 10, 5)
    particle_signal, trigger, recovery, *_ = build_rule(minutes, {"metric": "PM2.5", "kind": "relative"})
    particle_state, _ = detect_runs(particle_signal, trigger, recovery, 10, 5)
    particle_rise = bool(not particle_state.empty and particle_state.iloc[-1] == 1)
    voc_signal = five_minute(minutes, "VOC")
    delta = voc_signal.iloc[-1] - voc_signal.iloc[-6] if len(voc_signal) >= 6 else float("nan")
    direction = "Unavailable" if pd.isna(delta) else "Increasing" if delta > 5 else "Decreasing" if delta < -5 else "Little recent change"
    room = replace(base, temperature=values["SEN_T"], humidity=values["SEN_H"], voc=values["VOC"],
                   nox=values["NOx"], pm25=values["PM2.5"], pm10=values["PM10"],
                   pm25_24h=daily["PM2.5"], pm10_24h=daily["PM10"], observed_age_seconds=age,
                   history_minutes=len(minutes), temperature_confirmed=temperature_confirmed,
                   humidity_confirmed=humidity_confirmed, voc_active=voc_active, particle_rise=particle_rise,
                   voc_direction=direction, voc_forecast=None)
    conditions = build_conditions(room, profile)
    if not room.stale:
        for key, metric in (("temperature", "SEN_T"), ("humidity", "SEN_H"), ("particles", "PM2.5"), ("voc", "VOC")):
            if pd.isna(values[metric]):
                condition = conditions[key]
                conditions[key] = replace(condition, value="—", status="Recent values unavailable", tone="muted",
                                          description="Insufficient valid recent readings or sensor warmup.",
                                          action="", outlook="")
        conditions["voc"] = replace(conditions["voc"], outlook="")
        if pd.isna(particle_signal.iloc[-1]) and pd.notna(values["PM2.5"]) and daily["PM2.5"] is not None:
            conditions["particles"] = replace(conditions["particles"],
                description="24-hour context is available; recent relative-rise context is incomplete.")
    return LiveRoomView(room, conditions, minutes, observed, result.error,
                        particle_recent_ready=bool(pd.notna(particle_state.iloc[-1])))


def trend_values(minutes: pd.DataFrame, metric: str, hours: int, now: datetime) -> pd.Series:
    if metric not in METRICS or hours not in HISTORY_HOURS.values():
        raise ValueError("Unsupported measurement or history range.")
    if minutes.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    signal = five_minute(minutes, METRICS[metric])
    signal = signal.loc[signal.index >= pd.Timestamp(now) - pd.Timedelta(hours=hours)]
    spacing = 5 if hours <= 24 else 30
    plotted = signal.loc[signal.index.minute % spacing == 0]
    gaps = signal.loc[signal.isna() & ~signal.index.isin(plotted.index)]
    return pd.concat([plotted, gaps]).sort_index().tz_convert("Asia/Nicosia")
