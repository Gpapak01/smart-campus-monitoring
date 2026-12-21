from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dashboard_mockup.kios_data import HistoryResult, readings_frame
from dashboard_mockup.room_states import MODEL_ROOT, ROOT, TITLES, RoomStateService, sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def labels_at(timestamps, protocol, margin_seconds=0):
    times = pd.DatetimeIndex(timestamps)
    opening = pd.Timestamp(protocol["opening_utc"])
    closing = pd.Timestamp(protocol["closing_utc"])
    door = np.where((times >= opening) & (times < closing), "Open", "Closed").astype(object)
    if margin_seconds:
        near = (abs(times - opening).total_seconds() <= margin_seconds) | (abs(times - closing).total_seconds() <= margin_seconds)
        door[near] = None
    return pd.DataFrame({"source_timestamp_utc": times, "door_actual": door, "occupancy_actual": "Occupied"})


def state_metrics(predictions):
    rows = []
    for (task, candidate), group in predictions.groupby(["task", "key"], sort=False):
        known = group.loc[group.actual.notna()]
        ready = known.loc[known.state.ne("Unavailable")]
        recalls = {state: float(part.state.eq(state).mean()) for state, part in ready.groupby("actual")}
        ordered = ready.sort_values("source_timestamp_utc")
        gaps = ordered.source_timestamp_utc.diff().dt.total_seconds()
        flips = ordered.state.ne(ordered.state.shift()) & gaps.le(45)
        rows.append({"task": task, "key": candidate, "labelled_rows": len(known), "available_rows": len(ready),
                     "availability": len(ready) / len(known) if len(known) else None,
                     "accuracy": float(ready.state.eq(ready.actual).mean()) if len(ready) else None,
                     "balanced_accuracy": float(np.mean(list(recalls.values()))) if len(recalls) == 2 else None,
                     "open_recall": recalls.get("Open"), "closed_recall": recalls.get("Closed"),
                     "occupied_recall": recalls.get("Occupied"), "empty_recall": recalls.get("Empty"),
                     "prediction_flips": int(flips.sum()),
                     "false_empty_rows": int((ready.actual.eq("Occupied") & ready.state.eq("Empty")).sum())})
    return pd.DataFrame(rows)


def prediction_runs(predictions):
    runs = []
    for candidate, group in predictions.groupby("key", sort=False):
        group = group.sort_values("source_timestamp_utc").copy()
        changed = (group.state.ne(group.state.shift()) | group.actual.ne(group.actual.shift())
                   | group.block.ne(group.block.shift()) | group.source_timestamp_utc.diff().dt.total_seconds().gt(45))
        for _, part in group.groupby(changed.cumsum()):
            start, end = part.source_timestamp_utc.iloc[[0, -1]]
            runs.append({"key": candidate, "task": part.task.iloc[0], "block": part.block.iloc[0],
                         "state": part.state.iloc[0], "actual": part.actual.iloc[0],
                         "correct": bool(part.state.iloc[0] == part.actual.iloc[0]), "rows": len(part),
                         "start_utc": start, "last_utc": end,
                         "observed_span_minutes": (end - start).total_seconds() / 60})
    return pd.DataFrame(runs)


def action_metrics(predictions, opening, closing):
    output = []
    for candidate, group in predictions.loc[predictions.task.eq("Door")].groupby("key", sort=False):
        group = group.sort_values("source_timestamp_utc")
        for action, target, boundary in ((opening, "Open", closing), (closing, "Closed", None)):
            before = group.loc[group.source_timestamp_utc.lt(action)].tail(3)
            already = bool(len(before) and before.state.iloc[-1] == target)
            opposite_confirmed = bool(len(before) == 3 and before.state.ne(target).all()
                                      and before.state.ne("Unavailable").all()
                                      and before.source_timestamp_utc.diff().dt.total_seconds().dropna().le(45).all()
                                      and (action - before.source_timestamp_utc.iloc[-1]).total_seconds() <= 45)
            after = group.loc[group.source_timestamp_utc.gt(action)]
            if boundary is not None:
                after = after.loc[after.source_timestamp_utc.lt(boundary)]
            first = after.loc[after.state.eq(target)]
            confirmed = None
            streak = []
            for record in after.itertuples():
                if record.state != target:
                    streak = []
                    continue
                if streak and (record.source_timestamp_utc - streak[-1]).total_seconds() > 45:
                    streak = []
                streak.append(record.source_timestamp_utc)
                if len(streak) == 3:
                    confirmed = record.source_timestamp_utc
                    break
            output.append({"key": candidate, "action_utc": action, "target": target,
                           "already_target_before_action": already, "opposite_confirmed_before_action": opposite_confirmed,
                           "first_target_minutes": (first.source_timestamp_utc.iloc[0] - action).total_seconds() / 60 if len(first) else None,
                           "three_reading_confirmation_minutes": (confirmed - action).total_seconds() / 60 if confirmed is not None else None,
                           "eligible_action_confirmed_within_5min": bool(opposite_confirmed and confirmed is not None
                                                                         and (confirmed - action).total_seconds() <= 300),
                           "interpretation": "Retrospective source-time response,not actual app delivery latency"})
    return pd.DataFrame(output)


def trusted_background(session, source_day):
    audits = [json.loads(line) for line in (session / "background_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    name = f"background_{source_day}.joblib"
    entry = next(item for item in audits if item["file"] == name)
    content = (session / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError("Recorded background checksum mismatch.")
    result = joblib.load(io.BytesIO(content))
    for audit in result["audits"]:
        if pd.Timestamp(audit["latest_training_target_utc"]) >= pd.Timestamp(source_day, tz="UTC"):
            raise ValueError("Background training includes the evaluation date.")
    return result


def compare_recording(packets, recorded):
    lookup = {packet["source_timestamp_utc"]: packet for packet in packets}
    errors = []
    comparisons = 0
    for saved in recorded:
        replay = lookup.get(saved["source_timestamp_utc"])
        if replay is None:
            continue
        current = {row["key"]: row for row in replay["rows"]}
        for previous in saved["rows"]:
            row = current[previous["key"]]
            comparisons += 1
            if row["state"] != previous["state"] or not np.isclose(
                    row["score_uncalibrated"], previous["score_uncalibrated"], rtol=1e-10, atol=1e-12):
                errors.append({"source": saved["source_timestamp_utc"], "key": previous["key"]})
            old_inputs = saved["inputs"].get(previous["key"], {})
            new_inputs = replay["inputs"].get(previous["key"], {})
            if set(old_inputs) != set(new_inputs) or any(not np.isclose(old_inputs[key], new_inputs[key], rtol=1e-10, atol=1e-12) for key in old_inputs):
                errors.append({"source": saved["source_timestamp_utc"], "key": previous["key"], "kind": "inputs"})
    return {"compared_outputs": comparisons, "mismatches": errors}


def plot_results(predictions, path):
    keys = list(TITLES)
    first = predictions.loc[predictions.key.eq(keys[0])].sort_values("source_timestamp_utc")
    times = pd.DatetimeIndex(first.source_timestamp_utc).tz_convert("Asia/Nicosia").tz_localize(None)
    figure, axes = plt.subplots(2, 1, figsize=(13, 7), gridspec_kw={"height_ratios": [6, 3]}, sharex=True)
    for axis, task in zip(axes, ("Door", "Occupancy")):
        selected = [key for key, (kind, _) in TITLES.items() if kind == task]
        matrix = np.array([predictions.loc[predictions.key.eq(key)].sort_values("source_timestamp_utc").state.eq(
            predictions.loc[predictions.key.eq(key)].sort_values("source_timestamp_utc").actual).to_numpy() for key in selected], dtype=int)
        axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap=matplotlib.colors.ListedColormap(["#d86f67", "#62b39c"]), vmin=0, vmax=1)
        axis.set_yticks(range(len(selected)), [TITLES[key][1] for key in selected], fontsize=9)
        axis.set_title(task + " · green correct / red wrong", loc="left", fontsize=11)
    positions = np.linspace(0, len(times) - 1, 8).astype(int)
    axes[-1].set_xticks(positions, [times[position].strftime("%H:%M") for position in positions])
    axes[-1].set_xlabel("13 December 2026 · Cyprus local time · retrospective replay, not live delivery")
    figure.suptitle("First room0036 visit: frozen candidates, no retraining\nOccupancy stayed occupied; door closed → open → closed")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def evaluate(protocol_path, output):
    protocol = read_json(protocol_path)
    session = ROOT / protocol["recording_directory"]
    snapshot = ROOT / protocol["snapshot_directory"]
    source_paths = [protocol_path, session / "context_readings.csv", session / "protocol.json", session / "predictions.jsonl",
                    session / "background_audit.jsonl", session / "background_2026-12-13.joblib", MODEL_ROOT / "manifest.json",
                    snapshot / "2026-12-13.json", snapshot / "manifest.json"]
    source_hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in source_paths}
    preparation = read_json(session / "protocol.json")
    if sha256(session / "context_readings.csv") != preparation["context_sha256"] or sha256(MODEL_ROOT / "manifest.json") != preparation["classifier_manifest_sha256"]:
        raise ValueError("Recorded context or model manifest changed.")
    raw_payload = read_json(snapshot / "2026-12-13.json")
    manifest = read_json(snapshot / "manifest.json")
    if manifest["status"] != "complete" or sha256(snapshot / "2026-12-13.json") != manifest["days"][0]["sha256"]:
        raise ValueError("New raw snapshot validation failed.")
    fresh = readings_frame(raw_payload["feeds"])
    context = pd.read_csv(session / "context_readings.csv", index_col="timestamp_utc", float_precision="round_trip")
    context.index = pd.to_datetime(context.index, format="mixed", utc=True)
    overlap = context.index.intersection(fresh.index)
    np.testing.assert_allclose(context.loc[overlap].to_numpy(dtype=float), fresh.loc[overlap, context.columns].to_numpy(dtype=float), rtol=0, atol=0, equal_nan=True)
    combined = pd.concat([context, fresh.loc[~fresh.index.isin(context.index)]], verify_integrity=True).sort_index()
    cutoff = pd.Timestamp(protocol["end_utc"])
    combined = combined.loc[combined.index <= cutoff]
    opening_row = fresh.loc[fresh.SEQ.eq(protocol["opening_seq"])]
    closing_row = fresh.loc[fresh.SEQ.eq(protocol["closing_seq"])]
    if len(opening_row) != 1 or len(closing_row) != 1:
        raise ValueError("Action sequences are missing or ambiguous.")
    opening, closing = opening_row.index[0], closing_row.index[0]
    if opening != pd.Timestamp(protocol["opening_utc"]) or closing != pd.Timestamp(protocol["closing_utc"]):
        raise ValueError("Sequence/time anchors do not match the protocol.")
    start = opening - pd.Timedelta(minutes=30)
    selected = combined.index[(combined.index >= start) & (combined.index <= cutoff)]
    if len(selected) == 0 or selected.to_series().diff().dt.total_seconds().dropna().gt(45).any():
        raise ValueError("Visit data missing or discontinuous.")
    service = RoomStateService()
    background = trusted_background(session, "2026-12-13")
    service.background["2026-12-13"] = (background["audits"], background["models"])
    computed_at = datetime.now(timezone.utc).isoformat()
    packets = service.predict(HistoryResult("0036", combined, cutoff.to_pydatetime(), None), cutoff.to_pydatetime(), selected)
    recorded = [json.loads(line) for line in (session / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    parity = compare_recording(packets, recorded)
    if parity["mismatches"] or parity["compared_outputs"] == 0:
        raise ValueError("Replay does not reproduce the saved live model inputs/outputs.")
    rows = []
    for packet in packets:
        stamp = pd.Timestamp(packet["source_timestamp_utc"])
        for row in packet["rows"]:
            rows.append({"source_timestamp_utc": stamp, "local_time": stamp.tz_convert("Asia/Nicosia").isoformat(),
                         "SEQ": packet["source_reading"]["SEQ"], **row, "prediction_kind": "retrospective_replay",
                         "computed_at_utc": computed_at})
    predictions = pd.DataFrame(rows).merge(labels_at(selected, protocol), on="source_timestamp_utc", validate="many_to_one")
    predictions["actual"] = np.where(predictions.task.eq("Door"), predictions.door_actual, predictions.occupancy_actual)
    predictions["block"] = np.where(predictions.source_timestamp_utc.lt(opening), "closed_baseline",
                                     np.where(predictions.source_timestamp_utc.lt(closing), "open_occupied", "closed_occupied"))
    main = state_metrics(predictions)
    boundary_labels = labels_at(selected, protocol, 60).set_index("source_timestamp_utc")
    sensitivity = predictions.copy()
    sensitivity.loc[sensitivity.task.eq("Door"), "actual"] = sensitivity.loc[sensitivity.task.eq("Door"), "source_timestamp_utc"].map(boundary_labels.door_actual)
    sensitivity = state_metrics(sensitivity)
    actions = action_metrics(predictions, opening, closing)
    runs = prediction_runs(predictions)
    checks = []
    for observation in protocol["display_observations"]:
        source = pd.Timestamp(observation["source_local"])
        for key, expected in observation["states"].items():
            found = predictions.loc[predictions.source_timestamp_utc.eq(source) & predictions.key.eq(key)]
            checks.append({"source_timestamp_utc": source.tz_convert("UTC"), "key": key, "reported_state": expected,
                           "replayed_state": found.state.iloc[0] if len(found) else "Not in replay",
                           "matches": bool(len(found) and found.state.iloc[0] == expected)})
    protected = {path: sha256(ROOT / path) for path in source_hashes}
    if protected != source_hashes:
        raise ValueError("An input changed during evaluation.")
    output.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    main.to_csv(output / "metrics.csv", index=False)
    sensitivity.to_csv(output / "boundary_sensitivity.csv", index=False)
    pd.concat([state_metrics(part).assign(block=block) for block, part in predictions.groupby("block")]).to_csv(output / "per_block.csv", index=False)
    actions.to_csv(output / "door_actions.csv", index=False)
    runs.to_csv(output / "prediction_runs.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "manual_display_checks.csv", index=False)
    plot_results(predictions, output / "comparison.png")
    result = {"computed_at_utc": computed_at, "protocol": protocol, "sources_sha256": source_hashes,
              "script_sha256": sha256(Path(__file__)), "source_rows": len(selected), "parity_with_recorded_live": parity,
              "raw_overlap_rows_exactly_equal": len(overlap), "source_start_utc": selected.min().isoformat(),
              "source_end_utc": selected.max().isoformat(), "classifier_refits": 0, "background_refits": 0,
              "output_sha256": {path.name: sha256(path) for path in output.iterdir() if path.is_file()}}
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(main[["key", "accuracy", "balanced_accuracy", "occupied_recall", "prediction_flips"]].round(5).to_string(index=False))
    print(actions[["key", "target", "already_target_before_action", "three_reading_confirmation_minutes"]].to_string(index=False))
    print(json.dumps({"parity": parity, "manual_display_matches": sum(item["matches"] for item in checks), "manual_display_checks": len(checks), "output": output.relative_to(ROOT).as_posix()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen room-state visit replay; no model fitting or old-file replacement.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    evaluate(arguments.protocol.resolve(), arguments.output.resolve())
