import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from download_experiment_data import SENSOR_FIELDS
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import METRICS, fit_pipeline, make_features


SCENARIOS = {
    "original": {"original"},
    "plus_recalled_locked": {"original", "recalled_locked"},
    "plus_all_likely": {"original", "recalled_locked", "likely_locked"},
}
EMPTY_DAYS = ["2026-10-17", "2026-10-20", "2026-10-24", "2026-10-30", "2026-11-02", "2026-11-03", "2026-11-20", "2026-11-25"]
CANDIDATES = [
    ("majority_baseline", "history"),
    ("logistic_regression", "history"),
    ("logistic_regression", "changes"),
    ("random_forest", "combined"),
    ("gradient_boosting", "combined"),
]


def revised_intervals(intervals, events, frame):
    revised = intervals.copy()
    revised["label_evidence"] = "original"
    lookup = events.set_index("event_id").to_dict("index")
    additions = []
    for name, departure_id, return_id, evidence in [
        ("G017", "E015", "E016", "recalled_locked"),
        ("G030", "E051", "E052", "likely_locked"),
        ("G020", "E079", "E080", "likely_locked"),
    ]:
        departure, returned = lookup[departure_id], lookup[return_id]
        start = departure["latest_event_utc"] or departure["anchor_utc"]
        end = returned["anchor_utc"]
        note = (
            "User recalls everyone leaving, locking the room, eating, then returning; not continuously observed."
            if evidence == "recalled_locked" else
            "User believes this was a similar locked-room departure, but does not specifically recall it."
        )
        if departure_id == "E051":
            note += " Start is approximate, without known uncertainty bounds; no departure-latency claim."
        if departure_id == "E079":
            note += " Start uses latest plausible departure bound, not the late written anchor; no departure-latency claim."
        row = {column: "" for column in revised.columns}
        row.update({
            "interval_id": name, "experiment_date": departure["experiment_date"], "board_id": "0036",
            "start_event_id": departure_id, "end_event_id": return_id,
            "start_anchor_utc": departure["anchor_utc"], "end_anchor_utc": end,
            "start_utc": start, "end_utc_exclusive": end,
            "occupancy_count": 0, "occupancy_state": "empty", "door_state": "closed",
            "occupancy_confidence": evidence, "door_confidence": evidence,
            "timing_review": departure["timing_confidence"], "label_evidence": evidence,
            "duration_minutes": (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 60,
            "occupancy_candidate": True, "door_candidate": False, "notes": note,
        })
        additions.append(row)
    revised = pd.concat([revised, pd.DataFrame(additions)], ignore_index=True)
    data = frame.copy()
    data["label"] = np.nan
    data["interval"] = ""
    data["evidence"] = ""
    data["door_context"] = ""
    for interval in revised[revised["occupancy_candidate"]].to_dict("records"):
        mask = data["timestamp_utc"].ge(pd.Timestamp(interval["start_utc"])) & data["timestamp_utc"].lt(pd.Timestamp(interval["end_utc_exclusive"]))
        if data.loc[mask, "label"].notna().any():
            raise ValueError("Revised occupancy intervals overlap.")
        data.loc[mask, "label"] = int(interval["occupancy_state"] == "occupied")
        data.loc[mask, "interval"] = interval["interval_id"]
        data.loc[mask, "evidence"] = interval["label_evidence"]
        data.loc[mask, "door_context"] = interval["door_state"]
    return revised, data


def add_change_features(frame, history):
    result = frame.copy()
    changes = []
    for metric in METRICS:
        for minutes in [1, 5]:
            name = f"{metric}__minus_mean_{minutes}min"
            result[name] = result[f"{metric}__current"] - result[f"{metric}__mean_{minutes}min"]
            changes.append(name)
    for prefix in ["T", "H"]:
        name = f"SEN_minus_BME_{prefix}"
        result[name] = result[f"SEN_{prefix}__current"] - result[f"BME_{prefix}__current"]
        changes.append(name)
    change_columns = changes + [f"{metric}__std_5min" for metric in METRICS]
    return result, {"history": history, "changes": change_columns, "combined": history + changes}


def evaluate_rows(rows):
    truth = rows["label"].to_numpy(dtype=int)
    prediction = rows["prediction"].to_numpy(dtype=int)
    empty, occupied = truth == 0, truth == 1
    empty_recall = float((prediction[empty] == 0).mean()) if empty.any() else np.nan
    occupied_recall = float((prediction[occupied] == 1).mean()) if occupied.any() else np.nan
    occupied_hours = occupied.sum() * 30 / 3600
    starts = rows["day"].ne(rows["day"].shift()) | rows["timestamp_utc"].diff().dt.total_seconds().gt(45)
    starts |= rows["label"].ne(rows["label"].shift()) | rows["prediction"].ne(rows["prediction"].shift())
    blocks = rows.groupby(starts.cumsum(), sort=False)
    false_runs = sum(len(block) >= 3 and block["label"].iloc[0] == 1 and block["prediction"].iloc[0] == 0 for _, block in blocks)
    return {
        "balanced_accuracy": (empty_recall + occupied_recall) / 2,
        "accuracy": float((truth == prediction).mean()),
        "empty_recall": empty_recall, "occupied_recall": occupied_recall,
        "false_empty_fraction_when_occupied": 1 - occupied_recall,
        "false_empty_runs_at_least_3_readings": int(false_runs),
        "false_empty_runs_per_occupied_hour": false_runs / occupied_hours if occupied_hours else np.nan,
        "empty_rows": int(empty.sum()), "occupied_rows": int(occupied.sum()),
        "days": int(rows["day"].nunique()),
    }


def transition_results(rows, events):
    results = []
    for event in events.to_dict("records"):
        if event["timing_confidence"] != "reading_anchor" or event["event_type"] not in {"enter", "exit", "leave_temporarily"}:
            continue
        anchor = pd.Timestamp(event["anchor_utc"]) if event["anchor_utc"] else None
        if anchor is None:
            continue
        desired = int(int(event["occupancy_count_after"]) > 0)
        before = rows[(rows["timestamp_utc"] >= anchor - pd.Timedelta(minutes=1)) & (rows["timestamp_utc"] < anchor)]
        after = rows[(rows["timestamp_utc"] >= anchor) & (rows["timestamp_utc"] < anchor + pd.Timedelta(minutes=5))]
        if before.empty or after.empty or not before["label"].eq(1 - desired).all() or after["label"].iloc[0] != desired:
            continue
        if (after["timestamp_utc"].iloc[0] - anchor).total_seconds() > 45:
            continue
        after = after[after["label"].eq(desired)]
        status, delay, first_correct = "not_confirmed_within_5min", np.nan, np.nan
        correct = after[after["prediction"].eq(desired)]
        if len(correct):
            first_correct = (correct["timestamp_utc"].iloc[0] - anchor).total_seconds()
        if before["prediction"].iloc[-1] == desired:
            status = "already_new_state_before_action_not_a_detection"
        else:
            for offset in range(len(after) - 2):
                run = after.iloc[offset:offset + 3]
                if run["prediction"].eq(desired).all() and run["timestamp_utc"].diff().dt.total_seconds().dropna().le(45).all():
                    status = "confirmed_3_readings"
                    delay = (run["timestamp_utc"].iloc[-1] - anchor).total_seconds()
                    break
        results.append({
            "event_id": event["event_id"], "day": event["experiment_date"], "new_state": "occupied" if desired else "empty",
            "status": status, "confirmation_seconds": delay, "first_correct_seconds": first_correct,
            "available_after_seconds": (after["timestamp_utc"].iloc[-1] - anchor).total_seconds(),
        })
    return results


def unused_sensor_audit(label_manifest):
    frames = [pd.read_csv(ROOT / source["csv"], usecols=["created_at", *SENSOR_FIELDS]) for source in label_manifest["reading_sources"]]
    raw = pd.concat(frames, ignore_index=True).drop_duplicates("created_at")
    output = []
    for metric in SENSOR_FIELDS:
        values = pd.to_numeric(raw[metric], errors="coerce")
        role = "identifier_or_sequence_not_model_input" if metric in {"ID", "SEQ"} else "not_in_this_bounded_comparison"
        if metric in METRICS:
            role = "included"
        output.append({"metric": metric, "numeric_rows": int(values.count()), "distinct_values": int(values.nunique()),
                       "min": values.min(), "median": values.median(), "max": values.max(), "role": role})
    return pd.DataFrame(output)


def main():
    label_destination = ROOT / "data/events/occupancy_revision_v2"
    destination = ROOT / "models/occupancy_sensitivity_v2"
    if destination.exists() or label_destination.exists():
        raise FileExistsError("Version exists; never overwrite a prior label revision or model comparison.")
    original = ROOT / "data/events/prepared_v1"
    frame, original_features, intervals, events, label_manifest, invalid_count = make_features(original)
    frame, features = add_change_features(frame, original_features["current_and_history"])
    revised, frame = revised_intervals(intervals, events, frame)
    label_destination.mkdir(parents=True)
    revised.to_csv(label_destination / "intervals.csv", index=False)
    clarification = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "october_17": "User specifically recalls everyone leaving, locking the room, going to eat, then returning; not continuously watched.",
        "october_30_and_november_20": "User imagines similar cases; less certain than October 17.",
        "timing": "October 30 remains approximate. November 20 starts at latest plausible departure bound. Neither departure is used for speed assessment.",
        "scope": "Only the three bounded between-visit gaps are added. No nights, weekends, or arbitrary before/after hours assumed empty.",
    }
    (label_destination / "clarifications.json").write_text(json.dumps(clarification, indent=2), encoding="utf-8")
    revision_manifest = {
        "parent_manifest_sha256": checksum(original / "manifest.json"), "reading_sources": label_manifest["reading_sources"],
        "outputs": {path.name: checksum(path) for path in label_destination.iterdir()},
    }
    (label_destination / "manifest.json").write_text(json.dumps(revision_manifest, indent=2), encoding="utf-8")
    labeled = frame[frame["label"].notna()].copy()
    days = sorted(labeled["day"].unique())
    folds = [[day] for day in EMPTY_DAYS]
    for number, day in enumerate(sorted(set(days) - set(EMPTY_DAYS))):
        folds[number % len(folds)].append(day)
    assert sorted(day for fold in folds for day in fold) == days
    destination.mkdir(parents=True)
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
        "purpose": "exploratory_grouped_day_sensitivity_not_independent_final_test",
        "all_days_previously_inspected": True, "folds": folds, "scenarios": {name: sorted(evidence) for name, evidence in SCENARIOS.items()},
        "candidates": CANDIDATES, "features": features, "decision_threshold": 0.5,
        "selection": "No nested selection or unbiased winner estimate; all fixed candidates reported, no deployment.",
        "timing": "Current/past sensor features only; no event times, labels, dates, IDs or sequence numbers as predictors.",
        "labels": "Original timings preserved. No transition trimming except bounded November 20 uncertainty.",
        "invalid_sensor_rows_excluded": invalid_count, "source_manifest_sha256": checksum(original / "manifest.json"),
        "revised_label_manifest_sha256": checksum(label_destination / "manifest.json"),
        "script_sha256": checksum(Path(__file__)),
        "metric_limits": "Rows correlated; occupied-hour false-run rate is based on nominal 30-second cadence and annotated occupied time only; not a 24/7 false-alarm rate.",
    }
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    audit = unused_sensor_audit(label_manifest)
    audit.to_csv(destination / "sensor_variation_audit.csv", index=False)
    comparisons, daily, context, predictions, transitions, composition = [], [], [], [], [], []
    with threadpool_limits(limits=2):
        for scenario, evidence in SCENARIOS.items():
            data = labeled[labeled["evidence"].isin(evidence)].copy()
            for (day, state, confidence), rows in data.groupby(["day", "label", "evidence"]):
                composition.append({"scenario": scenario, "day": day, "state": "occupied" if state else "empty", "evidence": confidence, "rows": len(rows), "nominal_minutes": len(rows) / 2})
            for model_name, feature_set in CANDIDATES:
                pieces = []
                columns = features[feature_set]
                for fold_number, validation_days in enumerate(folds):
                    training = data[~data["day"].isin(validation_days)]
                    validation = data[data["day"].isin(validation_days)]
                    assert set(training["day"]).isdisjoint(validation["day"])
                    assert training["label"].nunique() == 2
                    if validation.empty:
                        continue
                    model = fit_pipeline(model_name, training[columns], training["label"].astype(int))
                    piece = validation[["timestamp_utc", "SEQ", "day", "label", "interval", "evidence", "door_context"]].copy()
                    piece["prediction"] = model.predict(validation[columns])
                    piece["fold"] = fold_number
                    pieces.append(piece)
                oof = pd.concat(pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
                assert len(oof) == len(data) and oof["timestamp_utc"].is_unique
                identity = {"scenario": scenario, "model": model_name, "feature_set": feature_set}
                comparisons.append({**identity, **evaluate_rows(oof)})
                for day, rows in oof.groupby("day"):
                    daily.append({**identity, "day": day, **evaluate_rows(rows)})
                for door, rows in oof.groupby("door_context"):
                    context.append({**identity, "door_context": door, **evaluate_rows(rows)})
                transitions.extend({**identity, **row} for row in transition_results(oof, events))
                for name, value in identity.items():
                    oof[name] = value
                predictions.append(oof)
                print(f"{scenario}: {model_name}/{feature_set}, balanced={comparisons[-1]['balanced_accuracy']:.3f}, empty recall={comparisons[-1]['empty_recall']:.3f}, false-empty={comparisons[-1]['false_empty_fraction_when_occupied']:.3f}", flush=True)
    comparison = pd.DataFrame(comparisons)
    event_table = pd.DataFrame(transitions)
    for name, rows in [("comparison.csv", comparison), ("per_day.csv", pd.DataFrame(daily)), ("door_context.csv", pd.DataFrame(context)), ("event_response.csv", event_table), ("label_composition.csv", pd.DataFrame(composition))]:
        rows.to_csv(destination / name, index=False)
    pd.concat(predictions, ignore_index=True).to_csv(destination / "out_of_fold_predictions.csv.gz", index=False)
    document = ["""<!doctype html><html><head><meta charset='utf-8'><title>Occupancy label sensitivity</title><style>body{font:15px/1.5 system-ui;margin:30px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccd5df;padding:6px}.scroll{overflow:auto}.note{background:#fff4d6;padding:15px}</style></head><body>
<h1>Can longer empty-room examples help?</h1><p class='note'>Exploratory comparison, NOT an independent final test. Every prediction is generated by a model that excluded that entire day from training. However, these experiment days have already been inspected. No model is deployed and no calibrated occupancy probabilities are claimed.</p>
<p>Three label sets: original only; plus the recalled locked October 17 gap; plus all three gaps, including less-certain October 30 and November 20. The latter is a sensitivity check, not permission to label every unobserved hour empty. November 2 remains a continuous absence across its door-state change.</p>
<p>History features contain current readings and preceding 1/5-minute means and variability. Changes-only features use deviations from recent means, recent variability, and differences between the two temperature/humidity sensors. They do not use future readings. Random forest and gradient boosting use both. A preceding five-minute history is not a five-minute delay after each event.</p>
<p>Balanced accuracy averages the recognition rates for empty and occupied. False-empty fraction is the proportion of known occupied readings predicted empty. False-empty runs require at least three consecutive predictions (roughly one minute). Rates cover only annotated occupied periods, not a full-day deployment.</p><h2>All fixed candidates</h2>"""]
    document.append("<div class='scroll'>" + comparison.round(4).to_html(index=False) + "</div>")
    document.append("<h2>Response around precisely timed actions</h2><p>Three consecutive readings confirm the new state, within five minutes. Already predicting the new state before the action is not a successful detection. Approximate October 30 departure and bounded November 20 departure are excluded; exact returns may be assessed. Only changes bracketed by available labels are eligible.</p><div class='scroll'>" + event_table.round(2).to_html(index=False) + "</div>")
    document.append("<h2>Label composition</h2><div class='scroll'>" + pd.DataFrame(composition).to_html(index=False) + "</div>")
    document.append("<h2>What else is available?</h2><p>Pressure may reflect shared weather/HVAC rather than occupancy. PM1/PM4 are related particle channels, not independent people sensors. IMU measures movement of the device, not people elsewhere in the room. Battery, ID and sequence can create misleading shortcuts and are excluded. NOx variation is audited rather than assumed useful. The second room has no occupancy labels; historical unlabeled months cannot supply supervised occupancy truth.</p><div class='scroll'>" + audit.to_html(index=False) + "</div></body></html>")
    (destination / "index.html").write_text("".join(document), encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
                "outputs": {path.name: checksum(path) for path in destination.iterdir()}}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
