from __future__ import annotations

import hashlib
import io
import json
import warnings
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import RLock

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_limits

from compare_door_background_models import background_day, forecasting_design
from compare_door_particle_sets import build_particle_history
from compare_door_sensor_selection import build_long_history
from compare_occupancy_history import build_histories
from compare_occupancy_particle_sets import build_particle_history as occupancy_particles
from pressure_reassessment_features import build_pressure_history
from train_experiment_models import METRICS


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "models/room_state_live_v1"
PRESSURE_MODEL_ROOT = ROOT / "models/room_state_pressure_live_v1"
TITLES = {
    "door_A": ("Door", "A · Gas"), "door_B": ("Door", "B · Gas + particles"),
    "door_C": ("Door", "C · Equal A/B blend"), "door_D": ("Door", "D · Gas + background"),
    "door_E": ("Door", "E · Boosting + particles/background"), "door_F": ("Door", "F · Equal B/D blend"),
    "door_G": ("Door", "G · Gas + PM2.5/PM10 + pressure"),
    "door_H": ("Door", "H · Gas + PM1/PM2.5/PM10 + pressure"),
    "door_B2": ("Door", "B2 · B refit through 18 Dec morning"),
    "door_E17": ("Door", "E17 · E refit through 17 Dec"),
    "door_E2": ("Door", "E2 · E refit through 18 Dec morning"),
    "occupancy_A": ("Occupancy", "A · PM1 extended"), "occupancy_B": ("Occupancy", "B · PM1 + temperature/humidity"),
    "occupancy_blend": ("Occupancy", "Equal A/B blend"),
    "occupancy_A2": ("Occupancy", "A2 · A refit through 18 Dec morning"),
    "occupancy_B2": ("Occupancy", "B2 · B refit through 18 Dec morning"),
    "occupancy_blend2": ("Occupancy", "Equal A2/B2 blend"),
}
LOCK = RLock()


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_pressure_components():
    path = PRESSURE_MODEL_ROOT / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {"door_G", "door_H"}
    if manifest["status"] != "complete" or set(manifest["components"]) != expected or manifest["protocol"]["board_id"] != "0036":
        raise ValueError("Unexpected pressure comparison artifact set.")
    components = {}
    for key in sorted(expected):
        entry = manifest["components"][key]
        if entry["file"] != f"{key}.joblib":
            raise ValueError("Unexpected pressure model filename.")
        content = (PRESSURE_MODEL_ROOT / entry["file"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError("Pressure comparison model checksum mismatch.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            bundle = joblib.load(io.BytesIO(content))
        if bundle["board_id"] != "0036" or list(bundle["pipeline"].feature_names_in_) != bundle["feature_columns"]:
            raise ValueError("Pressure comparison input order or board mismatch.")
        components[key] = bundle
    metadata = {"manifest_path": path.relative_to(ROOT).as_posix(), "manifest_sha256": sha256(path),
                "components": manifest["components"], "protocol": manifest["protocol"]}
    return metadata, components


@lru_cache(maxsize=1)
def load_components():
    manifest = json.loads((MODEL_ROOT / "manifest.json").read_text(encoding="utf-8"))
    expected = {"door_A", "door_B", "door_D", "door_E", "occupancy_A", "occupancy_B"}
    if manifest["status"] != "complete" or set(manifest["components"]) != expected:
        raise ValueError("Unexpected live comparison artifact set.")
    components = {}
    for key in expected:
        entry = manifest["components"][key]
        if entry["file"] != f"{key}.joblib":
            raise ValueError("Unexpected model filename.")
        content = (MODEL_ROOT / entry["file"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError("Live comparison model checksum mismatch.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            bundle = joblib.load(io.BytesIO(content))
        if list(bundle["pipeline"].feature_names_in_) != bundle["feature_columns"]:
            raise ValueError("Live comparison input order mismatch.")
        components[key] = bundle
    try:
        pressure_metadata, pressure_components = load_pressure_components()
    except Exception:
        pressure_metadata, pressure_components = None, {}
    if pressure_components:
        manifest = {**manifest, "pressure_addon": pressure_metadata}
        components.update(pressure_components)
    return manifest, components


REFIT_HASHES = {
    "door_E17": "c5c161eb7aef64a06da289332a0dd19b6158cf5b78a6bc1bd45bb5f4f1c1095b",
    "door_B2": "7a66575dd494f8a31c50c96d389a339c5a7768f614e67dc6dd6d5c426c5fb92b",
    "door_E2": "64b8b6c280c847cd61642683f89eb47bca00b9649e7b21c93f55615b2f3e0b03",
    "occupancy_A2": "c8a6111c4004c00476f06557f304f2868ad024e9f48b4e5d2a79ab47ba36a0a9",
    "occupancy_B2": "5f0e53da85ddf6f6e7a21b9a14aa6051c81e28218da06549410d0f99650a683f",
}


@lru_cache(maxsize=1)
def comparison_components():
    manifest, originals = load_components()
    components = originals.copy()
    metadata = {}
    for key, digest in REFIT_HASHES.items():
        path = ROOT / "models" / "december_refits_20261218_v1" / f"{key}.joblib"
        if key == "door_E17":
            path = ROOT / "models/door_E17_live_v1.joblib"
        parent = "door_E" if key == "door_E17" else key[:-1]
        try:
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                bundle = joblib.load(io.BytesIO(content))
            if (bundle["board_id"] != "0036" or bundle["feature_columns"] != originals[parent]["feature_columns"]
                    or list(bundle["pipeline"].feature_names_in_) != bundle["feature_columns"]):
                continue
            metadata[key] = dict(sha256=digest, parent=parent, training_rows=int(bundle["training_rows"]),
                                 last_training_timestamp=bundle["last_training_timestamp"])
            components[key] = bundle
        except Exception:
            continue
    blends = {**manifest["protocol"]["blends"], "occupancy_blend2": ["occupancy_A2", "occupancy_B2"]}
    protocol = {**manifest["protocol"], "blends": blends, "december_refits": metadata}
    return {**manifest, "protocol": protocol}, components


def raw_readings(frame):
    result = frame.copy().reset_index(names="timestamp_utc")
    result["timestamp_utc"] = pd.to_datetime(result.timestamp_utc, utc=True)
    result["ID"] = 36
    result[METRICS] = result[METRICS].astype(float)
    return result


def feature_frames(frame, *, door_only=False):
    readings = raw_readings(frame)
    history, _, _ = build_long_history(readings)
    particles, _ = build_particle_history(readings, "PM1")
    door = history.join(particles, how="inner", validate="one_to_one")
    if "PRESS" in readings:
        try:
            pressure, _ = build_pressure_history(readings)
        except (ValueError, KeyError, TypeError):
            pressure = pd.DataFrame()
        if not pressure.empty:
            pressure = pressure.loc[pressure.pressure_ready_15min].set_index("timestamp_utc")
            columns = [column for column in pressure if column.startswith("long__PRESS__")]
            door = door.join(pressure[columns], how="left", validate="one_to_one")
    if door_only:
        return door, pd.DataFrame()
    occupancy, _ = build_histories(readings)
    pm = occupancy_particles(readings, occupancy, "PM1")
    columns = [column for column in pm if column.startswith("PM1__")]
    pm = pm.loc[pm["PM1__ready_15min"]]
    occupancy = occupancy.loc[occupancy.history_ready_15min].merge(
        pm[["timestamp_utc", *columns]], on="timestamp_utc", how="inner", validate="one_to_one")
    return door, occupancy.set_index("timestamp_utc")


def unavailable_rows(reason):
    return [{"task": task, "candidate": name, "key": key, "state": "Unavailable", "score_uncalibrated": None,
             "reason": reason} for key, (task, name) in TITLES.items()]


class RoomStateService:
    def __init__(self):
        self.background = {}
        self.lock = RLock()
        self._door_cache = None

    def dashboard_door(self, result, now):
        if result.board_id != "0036" or result.error or result.frame.empty:
            return None
        issued = pd.Timestamp(now)
        frame = result.frame.loc[result.frame.index <= issued]
        if frame.empty or (issued - frame.index.max()).total_seconds() > 90:
            return None
        with self.lock:
            if self._door_cache is not None:
                previous, packet = self._door_cache
                if frame.equals(previous):
                    return packet
            packets = self.predict(result, now, door_only=True)
            if not packets:
                return None
            packet = packets[-1]
            if any(row["key"] == "door_E2" and row["state"] in ("Open", "Closed") for row in packet["rows"]):
                self._door_cache = (frame.copy(), packet)
            return packet

    def predict(self, result, now, timestamps=None, *, door_only=False):
        issued = pd.Timestamp(now)
        if result.board_id != "0036":
            raise ValueError("Room-state comparison is restricted to board0036.")
        frame = result.frame.loc[result.frame.index <= issued].copy()
        last = frame.index.max() if not frame.empty else None
        def packet(timestamp, reason):
            source = frame.loc[timestamp] if timestamp is not None and timestamp in frame.index else None
            delay = max(0, (issued - timestamp).total_seconds()) if timestamp is not None else None
            return {"source_timestamp_utc": timestamp.isoformat() if timestamp is not None else None,
                    "issued_at_utc": issued.isoformat(), "rows": unavailable_rows(reason), "inputs": {}, "background": {},
                    "source_reading": {column: float(source[column]) if pd.notna(source[column]) and np.isfinite(float(source[column])) else None
                                       for column in ["SEQ", *METRICS, "PRESS"] if source is not None and column in source},
                    "delivery_delay_seconds": delay,
                    "delivery_kind": "live" if delay is not None and delay <= 90 else "delayed_replay_not_live_detection"}
        if last is None or (issued - last).total_seconds() > 120 or result.error:
            return [packet(last, "Stale/missing uploads or failed KIOS refresh; no estimate.")]
        try:
            manifest, components = comparison_components()
        except Exception:
            return [packet(last, "Comparison artifacts unavailable; prepare the fixed historical models first.")]
        try:
            door, occupancy = feature_frames(frame, door_only=True) if door_only else feature_frames(frame)
        except (ValueError, KeyError, TypeError):
            return [packet(last, "Insufficient valid continuous history; no estimate.")]
        requested = [last] if timestamps is None else list(timestamps)
        requested = [pd.Timestamp(stamp) for stamp in requested if pd.Timestamp(stamp) <= last]
        with self.lock, LOCK, threadpool_limits(limits=2):
            try:
                design, predictors = forecasting_design(door)
            except (ValueError, KeyError, TypeError):
                design, predictors = pd.DataFrame(), {}
            outputs = []
            for timestamp in requested:
                item = packet(timestamp, "About15continuous minutes required after a UTC-day/gap/invalid-data reset.")
                features = {}
                if timestamp in door.index:
                    features.update(door.loc[timestamp].to_dict())
                background_info = {}
                day = timestamp.strftime("%Y-%m-%d")
                if not design.empty and timestamp in set(design.timestamp_utc):
                    if day not in self.background:
                        try:
                            _, audits, fitted = background_day(design, predictors, day, [], "live_prior_days_only")
                        except Exception:
                            audits, fitted = [], {}
                        if fitted:
                            self.background[day] = (audits, fitted)
                    else:
                        audits, fitted = self.background[day]
                    row = design.loc[design.timestamp_utc.eq(timestamp)]
                    background_info = {"day": day, "audits": audits}
                    for metric in ("VOC", "NOx", "PM1", "PM2.5", "PM10"):
                        model = fitted.get((day, metric))
                        if model:
                            expected = float(row[f"origin__{metric}"].iloc[0] + model["pipeline"].predict(row[model["feature_columns"]])[0])
                            features[f"background_error__{metric}"] = float(row[f"actual__{metric}"].iloc[0] - expected)
                occupancy_features = occupancy.loc[timestamp].to_dict() if timestamp in occupancy.index else {}
                scores = {}
                resets = frame.index[frame.SEQ.diff().lt(0) | frame.index.to_series().diff().gt(pd.Timedelta(minutes=10))]
                anchor = max(frame.index[0], resets[resets <= timestamp].max()) if len(resets[resets <= timestamp]) else frame.index[0]
                for key, bundle in components.items():
                    if door_only and key != "door_E2":
                        continue
                    values = occupancy_features if key.startswith("occupancy") else features
                    required_age = 900 if key.startswith("occupancy") else 6 * 3600
                    if (timestamp - anchor).total_seconds() < required_age:
                        continue
                    columns = bundle["feature_columns"]
                    inputs = pd.DataFrame([{column: values.get(column, np.nan) for column in columns}], columns=columns)
                    if not np.isfinite(inputs.to_numpy(dtype=float)).all():
                        continue
                    try:
                        score = float(bundle["pipeline"].predict_proba(inputs)[0, 1])
                        if not np.isfinite(score) or not 0 <= score <= 1:
                            continue
                        scores[key] = score
                        item["inputs"][key] = inputs.iloc[0].to_dict()
                    except Exception:
                        continue
                for blend, members in manifest["protocol"]["blends"].items():
                    if all(member in scores for member in members):
                        scores[blend] = sum(scores[member] for member in members) / len(members)
                for row in item["rows"]:
                    key = row["key"]
                    if key in scores:
                        positive = scores[key] > .5
                        row.update(state=("Occupied" if positive else "Empty") if row["task"] == "Occupancy" else ("Open" if positive else "Closed"),
                                   score_uncalibrated=scores[key], reason="")
                    elif (key in REFIT_HASHES and key not in components) or (
                            key == "occupancy_blend2" and not {"occupancy_A2", "occupancy_B2"} <= components.keys()):
                        row["reason"] = "Refit model unavailable; check comparison files."
                    elif key.startswith("door"):
                        row["reason"] = "Needs valid15min histories,20min for background,prior100rows/two days,and6h gas context after restart/unknown start."
                        if key in {"door_G", "door_H"}:
                            row["reason"] = ("Pressure model artifacts unavailable." if key not in components else
                                             "Needs valid15min pressure/sensor history and the existing6h gas context after restart/unknown start.")
                item["background"] = background_info
                outputs.append(item)
            return outputs
