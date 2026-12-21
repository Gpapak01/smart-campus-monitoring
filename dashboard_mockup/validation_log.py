from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4

import joblib
import pandas as pd

from dashboard_mockup.room_states import MODEL_ROOT, ROOT, comparison_components, sha256


LOG_ROOT = ROOT / "data/live_validation"
LOCK = RLock()


def append_json(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


class ValidationSession:
    def __init__(self, path):
        self.path = Path(path).resolve()
        if self.path.parent != LOG_ROOT.resolve() or not self.path.name.startswith("node0036_"):
            raise ValueError("Invalid validation session path.")
        self.protocol = json.loads((self.path / "protocol.json").read_text(encoding="utf-8"))
        self.last_timestamp = None
        self.observations = []
        self.stopped = False
        if (self.path / "predictions.jsonl").exists():
            for line in (self.path / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                source = json.loads(line)["source_timestamp_utc"]
                if source:
                    self.last_timestamp = pd.Timestamp(source)
        if (self.path / "observations.jsonl").exists():
            self.observations = [json.loads(line) for line in (self.path / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
        self.stopped = (self.path / "finished.json").exists()

    @classmethod
    def start(cls, history, now):
        if (history.board_id != "0036" or history.frame.empty or history.error
                or pd.Timestamp(now).tzinfo is None
                or (pd.Timestamp(now) - history.frame.index.max()).total_seconds() > 120):
            raise ValueError("A valid0036source is needed before starting a recording.")
        manifest, _ = comparison_components()
        name = f"node0036_{pd.Timestamp(now):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        path = LOG_ROOT / name
        path.mkdir(parents=True, exist_ok=False)
        context = history.frame.loc[history.frame.index <= pd.Timestamp(now)]
        context.to_csv(path / "context_readings.csv", index_label="timestamp_utc", mode="x")
        protocol = {"board_id": "0036", "started_at_utc": pd.Timestamp(now).isoformat(),
                    "classifier_manifest_sha256": sha256(MODEL_ROOT / "manifest.json"),
                    "fixed_model_protocol": manifest["protocol"], "components": manifest["components"],
                    "context_sha256": sha256(path / "context_readings.csv"),
                    "ground_truth": "Unknown unless independently recorded. Recalled times are approximate. No automatic empty/night labels.",
                    "recording": "Active page only. Source time and issue/delivery delay retained. Closed-tab gaps are not uninterrupted live tests.",
                    "interpretation": "Scores uncalibrated. No tuning,automatic winner,security alert or chemical/adaptation diagnosis.",
                    "runtime_code_sha256": sha256(ROOT / "dashboard_mockup/room_states.py")}
        if manifest.get("pressure_addon"):
            protocol["pressure_addon"] = manifest["pressure_addon"]
            protocol["pressure_feature_code_sha256"] = sha256(ROOT / "pressure_reassessment_features.py")
        with (path / "protocol.json").open("x", encoding="utf-8") as handle:
            json.dump(protocol, handle, indent=2)
        return cls(path)

    def record_predictions(self, packets, service):
        with LOCK:
            if self.stopped:
                return
            for packet in packets:
                source = packet["source_timestamp_utc"]
                if source is None or self.last_timestamp is not None and pd.Timestamp(source) <= self.last_timestamp:
                    continue
                for day, (audits, models) in service.background.items():
                    path = self.path / f"background_{day}.joblib"
                    if models and not path.exists():
                        joblib.dump({"models": models, "audits": audits, "target_day": day}, path, compress=3)
                        append_json(self.path / "background_audit.jsonl", {"file": path.name, "sha256": sha256(path), "audits": audits})
                append_json(self.path / "predictions.jsonl", packet)
                self.last_timestamp = pd.Timestamp(source)

    def observe(self, door, occupancy, observed_at, now, confidence="Observed", previous_states_held=False, note=""):
        if door not in {"Open", "Closed", "Unknown"} or occupancy not in {"Occupied", "Empty", "Unknown"}:
            raise ValueError("Unsupported observed state.")
        if confidence not in {"Observed", "Recalled/approximate"}:
            raise ValueError("Unsupported observation confidence.")
        observed_at, now = pd.Timestamp(observed_at), pd.Timestamp(now)
        if observed_at.tzinfo is None or now.tzinfo is None or observed_at > now or len(note) > 500:
            raise ValueError("Use a timezone-aware past/current observation time and at most500note characters.")
        if self.stopped:
            raise ValueError("This recording has ended.")
        if self.observations and observed_at < pd.Timestamp(self.observations[-1]["observed_at_utc"]):
            raise ValueError("Keep observations in time order; record uncertainty in the note instead.")
        item = {"id": uuid4().hex, "recorded_at_utc": now.tz_convert("UTC").isoformat(),
                "observed_at_utc": observed_at.tz_convert("UTC").isoformat(), "door": door, "occupancy": occupancy,
                "confidence": confidence, "previous_states_held_until_this_observation": bool(previous_states_held), "note": note}
        with LOCK:
            append_json(self.path / "observations.jsonl", item)
            self.observations.append(item)
        return item

    def finish(self, now):
        with LOCK:
            if not self.stopped:
                with (self.path / "finished.json").open("x", encoding="utf-8") as handle:
                    json.dump({"finished_at_utc": pd.Timestamp(now).isoformat(),
                               "ground_truth_after_last_observation": "Unknown; not automatically carried forward"}, handle)
                self.stopped = True


def known_intervals(observations):
    result = []
    for previous, current in zip(observations, observations[1:]):
        if (current["previous_states_held_until_this_observation"]
                and previous["confidence"] == current["confidence"] == "Observed"):
            result.append({"start": previous["observed_at_utc"], "end": current["observed_at_utc"],
                           "door": previous["door"], "occupancy": previous["occupancy"]})
    return result
