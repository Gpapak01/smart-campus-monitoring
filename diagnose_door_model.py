import html
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from threadpoolctl import threadpool_limits

from prepare_experiment_labels import LOCAL_ZONE, ROOT, checksum
from train_experiment_models import METRICS, fit_pipeline, make_features


PANELS = [
    ("VOC index", ["VOC"]), ("Temperature (C)", ["BME_T", "SEN_T"]),
    ("Humidity (%RH)", ["BME_H", "SEN_H"]), ("Particles (ug/m3)", ["PM2.5", "PM10"]),
]


def attach_context(frame, intervals):
    result = frame.copy()
    result["occupancy_count"] = np.nan
    result["known_state_age_min"] = np.nan
    previous = None
    state_start = None
    for interval in intervals[intervals["door_candidate"]].sort_values("start_utc").to_dict("records"):
        start, end = pd.Timestamp(interval["start_utc"]), pd.Timestamp(interval["end_utc_exclusive"])
        continuous = previous and previous["end_utc_exclusive"] == interval["start_utc"] and previous["door_state"] == interval["door_state"] and previous["experiment_date"] == interval["experiment_date"]
        if not continuous:
            state_start = start
        mask = result["timestamp_utc"].ge(start) & result["timestamp_utc"].lt(end)
        result.loc[mask, "occupancy_count"] = int(interval["occupancy_count"])
        result.loc[mask, "known_state_age_min"] = (result.loc[mask, "timestamp_utc"] - state_start).dt.total_seconds() / 60
        previous = interval
    return result


def summarize(rows):
    known = rows[rows["door_label"].notna()].copy().sort_values("timestamp_utc")
    closed = known["door_label"].eq(0)
    opened = known["door_label"].eq(1)
    closed_recall = known.loc[closed, "prediction"].eq(0).mean() if closed.any() else np.nan
    open_recall = known.loc[opened, "prediction"].eq(1).mean() if opened.any() else np.nan
    output = {
        "rows": len(known), "days": known["day"].nunique(),
        "closed_rows": int(closed.sum()), "open_rows": int(opened.sum()),
        "closed_recall": closed_recall, "open_recall": open_recall,
        "balanced_accuracy": (closed_recall + open_recall) / 2,
        "accuracy": known["prediction"].eq(known["door_label"]).mean(),
        "false_open_fraction_when_closed": 1 - closed_recall,
        "false_closed_fraction_when_open": 1 - open_recall,
    }
    starts = known["day"].ne(known["day"].shift()) | known["timestamp_utc"].diff().dt.total_seconds().gt(45)
    starts |= known["door_label"].ne(known["door_label"].shift()) | known["prediction"].ne(known["prediction"].shift())
    blocks = list(known.groupby(starts.cumsum(), sort=False))
    for name, truth, desired, count in [("false_open", 0, 1, closed.sum()), ("false_closed", 1, 0, opened.sum())]:
        runs = sum(len(block) >= 3 and block["door_label"].iloc[0] == truth and block["prediction"].iloc[0] == desired for _, block in blocks)
        output[f"{name}_runs_3_readings"] = int(runs)
        output[f"{name}_runs_per_known_state_hour"] = runs / (count / 120) if count else np.nan
    return output


def pure_actions(intervals, events):
    candidates = intervals[intervals["door_candidate"]]
    event_lookup = events.set_index("event_id").to_dict("index")
    actions = []
    for interval in candidates.to_dict("records"):
        prior = candidates[candidates["end_event_id"] == interval["start_event_id"]]
        if prior.empty:
            continue
        previous = prior.iloc[0]
        event = event_lookup[interval["start_event_id"]]
        if event["event_type"] not in {"open_door", "close_door"} or event["timing_confidence"] != "reading_anchor":
            continue
        if previous["door_state"] == interval["door_state"] or int(previous["occupancy_count"]) != int(interval["occupancy_count"]) or int(interval["occupancy_count"]) < 1:
            continue
        actions.append({
            "event_id": interval["start_event_id"], "day": event["experiment_date"],
            "anchor_utc": interval["start_utc"], "end_utc": interval["end_utc_exclusive"],
            "anchor_cyprus_local": pd.Timestamp(interval["start_utc"]).tz_convert(LOCAL_ZONE).isoformat(),
            "previous_start_utc": previous["start_utc"], "new_state": interval["door_state"],
            "people": int(interval["occupancy_count"]),
        })
    return actions


def diagnose_actions(predictions, actions):
    output, changes = [], []
    for action in actions:
        day_rows = predictions[predictions["day"] == action["day"]]
        if day_rows.empty:
            continue
        anchor = pd.Timestamp(action["anchor_utc"])
        before_start = max(anchor - pd.Timedelta(minutes=1), pd.Timestamp(action["previous_start_utc"]))
        upper = min(anchor + pd.Timedelta(minutes=10), pd.Timestamp(action["end_utc"]))
        before = day_rows[day_rows["timestamp_utc"].ge(before_start) & day_rows["timestamp_utc"].lt(anchor)]
        after = day_rows[day_rows["timestamp_utc"].ge(anchor) & day_rows["timestamp_utc"].lt(upper)]
        desired = int(action["new_state"] == "open")
        status, delay = "not_confirmed_within_available_10min", np.nan
        if before.empty or after.empty:
            status = "insufficient_predictions"
        elif before["prediction"].iloc[-1] == desired:
            status = "already_new_state_before_action_not_detection"
        else:
            for offset in range(len(after) - 2):
                run = after.iloc[offset:offset + 3]
                if run["prediction"].eq(desired).all() and run["timestamp_utc"].diff().dt.total_seconds().dropna().le(45).all():
                    status = "confirmed_3_readings"
                    delay = (run["timestamp_utc"].iloc[-1] - anchor).total_seconds()
                    break
        result = {**action, "status": status, "confirmation_seconds": delay,
                  "confirmed_within_2min": bool(delay <= 120) if pd.notna(delay) else False,
                  "confirmed_within_5min": bool(delay <= 300) if pd.notna(delay) else False,
                  "available_minutes": (upper - anchor).total_seconds() / 60}
        for lower, higher in [(0, 1), (1, 2), (2, 5), (5, 10)]:
            window = after[after["timestamp_utc"].ge(anchor + pd.Timedelta(minutes=lower)) & after["timestamp_utc"].lt(anchor + pd.Timedelta(minutes=higher))]
            result[f"correct_fraction_{lower}_{higher}min"] = window["prediction"].eq(desired).mean() if len(window) else np.nan
            for metric in METRICS:
                column = f"{metric}__current"
                changes.append({"event_id": action["event_id"], "day": action["day"], "new_state": action["new_state"],
                                "metric": metric, "window_start_min": lower, "window_end_min": higher,
                                "before_rows": len(before), "after_rows": len(window),
                                "before_median": before[column].median(), "after_median": window[column].median(),
                                "change": window[column].median() - before[column].median()})
        output.append(result)
    return output, changes


def plot_day(rows, events, day, path):
    known = rows[rows["door_label"].notna()]
    lower = known["timestamp_utc"].min() - pd.Timedelta(minutes=10)
    upper = known["timestamp_utc"].max() + pd.Timedelta(minutes=10)
    frame = rows[rows["timestamp_utc"].between(lower, upper)].copy()
    frame["segment"] = frame["timestamp_utc"].diff().dt.total_seconds().gt(45).cumsum()
    figure = make_subplots(rows=6, cols=1, shared_xaxes=True, vertical_spacing=0.045)
    static, axes = plt.subplots(6, 1, figsize=(14, 12), sharex=True)
    for _, segment in frame.groupby("segment", sort=False):
        local = segment["timestamp_utc"].dt.tz_convert(LOCAL_ZONE).dt.tz_localize(None)
        for column, title, color in [("door_label", "Recorded door", "#2563eb"), ("prediction", "Model door", "#d97706")]:
            figure.add_trace(go.Scatter(x=local, y=segment[column], name=title, line={"color": color, "shape": "hv"}, connectgaps=False), row=1, col=1)
            axes[0].step(local, segment[column], where="post", color=color, label=title)
        wrong = segment["door_label"].notna() & segment["door_label"].ne(segment["prediction"])
        figure.add_trace(go.Scatter(x=local[wrong], y=segment.loc[wrong, "prediction"], mode="markers", marker={"color": "#dc2626", "size": 4}, name="Wrong known state"), row=1, col=1)
        axes[0].scatter(local[wrong], segment.loc[wrong, "prediction"], color="#dc2626", s=5, label="Wrong known state")
        figure.add_trace(go.Scatter(x=local, y=segment["score"], name="Model open score", line={"color": "#7c3aed"}), row=2, col=1)
        axes[1].plot(local, segment["score"], color="#7c3aed")
        for row, (title, metrics) in enumerate(PANELS, 3):
            for number, metric in enumerate(metrics):
                color = "#0284c7" if number == 0 else "#db2777"
                values = segment[f"{metric}__current"]
                figure.add_trace(go.Scatter(x=local, y=values, name=metric, line={"color": color}), row=row, col=1)
                axes[row - 1].plot(local, values, label=metric, color=color)
    for event in events.to_dict("records"):
        if event["experiment_date"] != day or not event["anchor_utc"]:
            continue
        anchor = pd.Timestamp(event["anchor_utc"])
        if lower <= anchor <= upper:
            local = anchor.tz_convert(LOCAL_ZONE).tz_localize(None)
            label = f"{event['event_id']}: {event['event_type']}"
            figure.add_annotation(x=local, y=1.08, text=label, textangle=-45, showarrow=False, yref="y", font={"size": 10}, row=1, col=1)
            axes[0].text(local, 1.08, event["event_id"], fontsize=7, rotation=45, ha="left", va="bottom")
            for row in range(1, 7):
                figure.add_vline(x=local, line_dash="dot", line_color="#64748b", row=row, col=1)
                axes[row - 1].axvline(local, color="#64748b", linestyle=":", alpha=0.5)
    figure.update_yaxes(tickvals=[0, 1], ticktext=["Closed", "Open"], row=1, col=1)
    figure.update_yaxes(range=[-0.1, 1.65], row=1, col=1)
    figure.update_yaxes(range=[-0.05, 1.05], title_text="Open score", row=2, col=1)
    figure.add_hline(y=0.5, line_dash="dash", line_color="#64748b", row=2, col=1)
    axes[0].set_yticks([0, 1], ["Closed", "Open"])
    axes[0].set_ylim(-0.1, 1.4)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].axhline(0.5, color="#64748b", linestyle="--")
    axes[1].set_ylabel("Open score")
    for row, (title, _) in enumerate(PANELS, 3):
        figure.update_yaxes(title_text=title, row=row, col=1)
        axes[row - 1].set_ylabel(title)
    for axis in axes:
        axis.grid(alpha=0.15)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(loc="upper right", fontsize=8)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1].set_xlabel("Cyprus local time. Dotted lines: recorded actions. Red dots: wrong known state.")
    static.suptitle(f"{day}: original door model, original test day", fontsize=15)
    static.tight_layout(rect=(0, 0, 1, 0.97))
    static.savefig(path, dpi=130)
    plt.close(static)
    figure.update_xaxes(tickformat="%H:%M")
    figure.update_xaxes(title_text="Cyprus local time (Asia/Nicosia)", row=6, col=1)
    figure.update_layout(height=1100, title=f"{day}: original model versus recorded door", template="plotly_white", hovermode="x unified", showlegend=True)
    return figure


def main():
    destination = ROOT / "reports/door_diagnostics_v1"
    if destination.exists():
        raise FileExistsError("Diagnostics already exist; preserve them and choose a new version.")
    trial = ROOT / "models/classification_trial_v1"
    manifest = json.loads((trial / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["outputs"].items():
        if checksum(trial / name) != digest:
            raise ValueError(f"Original trial output changed: {name}")
    bundle = joblib.load(trial / "door_model.joblib")
    protocol = bundle["protocol"]
    frame, _, intervals, events, label_manifest, _ = make_features(ROOT / "data/events/prepared_v1")
    frame = attach_context(frame, intervals)
    columns = bundle["feature_columns"]
    test = frame[frame["day"].isin(protocol["test_days"])].copy()
    test["prediction"] = bundle["pipeline"].predict(test[columns])
    test["score"] = bundle["pipeline"].predict_proba(test[columns])[:, 1]
    saved = pd.read_csv(trial / "test_predictions.csv.gz")
    saved = saved[saved["target"] == "door"].copy()
    saved["timestamp_utc"] = pd.to_datetime(saved["timestamp_utc"], format="mixed", utc=True)
    reproduced = test.merge(saved[["timestamp_utc", "prediction", "positive_class_score"]], on="timestamp_utc", suffixes=("", "_saved"), validate="one_to_one")
    assert len(reproduced) == len(test)
    assert reproduced["prediction"].eq(reproduced["prediction_saved"]).all()
    assert np.allclose(reproduced["score"], reproduced["positive_class_score"])
    destination.mkdir(parents=True)
    diagnostic_protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "diagnose_frozen_door_model_and_one_occupied_only_training_control",
        "original_test_days": protocol["test_days"], "development_folds": protocol["validation_folds"],
        "interpretation": "Original four-day results and selected-model development-CV diagnostics are separate. All days are already inspected; occupied-only refit is exploratory, not a fresh independent test.",
        "model": "fixed original Logistic Regression, current_and_history, threshold 0.5; no tuning",
        "scope": "Original prepared_v1 door labels only; occupancy_revision_v2 gaps are NOT door ground truth.",
        "action_scope": "Only precisely anchored open/close actions bracketed by certain door labels, with the same positive occupant count on both sides.",
        "timing": "Up to 10 minutes after an action, bounded by next labeled interval end; 3 consecutive readings confirm. Already-new prediction before action is not a successful detection.",
        "script_sha256": checksum(Path(__file__)), "trial_manifest_sha256": checksum(trial / "manifest.json"),
        "label_manifest_sha256": checksum(ROOT / "data/events/prepared_v1/manifest.json"),
        "reading_sources": label_manifest["reading_sources"], "models_deployed": False,
    }
    (destination / "protocol.json").write_text(json.dumps(diagnostic_protocol, indent=2), encoding="utf-8")
    predictions, fold_audit = [], []
    with threadpool_limits(limits=2):
        for variant in ["original_training", "occupied_only_training"]:
            validation_parts = []
            for fold_number, validation_days in enumerate(protocol["validation_folds"]):
                training = frame[frame["day"].isin(protocol["development_days"]) & ~frame["day"].isin(validation_days) & frame["door_label"].notna()]
                if variant == "occupied_only_training":
                    training = training[training["occupancy_count"].gt(0)]
                validation = frame[frame["day"].isin(validation_days)].copy()
                assert set(training["day"]).isdisjoint(validation["day"])
                assert training["door_label"].nunique() == 2
                model = fit_pipeline("logistic_regression", training[columns], training["door_label"].astype(int))
                validation["prediction"] = model.predict(validation[columns])
                validation["score"] = model.predict_proba(validation[columns])[:, 1]
                validation["cohort"] = "selected_model_development_CV_not_new_test"
                validation["fold"] = fold_number
                validation_parts.append(validation)
                fold_audit.append({"variant": variant, "fold": fold_number, "training_days": sorted(training["day"].unique()), "validation_days": validation_days, "training_rows": len(training)})
            if variant == "original_training":
                held = test.copy()
            else:
                training = frame[frame["day"].isin(protocol["development_days"]) & frame["door_label"].notna() & frame["occupancy_count"].gt(0)]
                model = fit_pipeline("logistic_regression", training[columns], training["door_label"].astype(int))
                held = test.copy()
                held["prediction"] = model.predict(held[columns])
                held["score"] = model.predict_proba(held[columns])[:, 1]
                joblib.dump({"pipeline": model, "feature_columns": columns, "protocol": diagnostic_protocol}, destination / "occupied_only_control.joblib")
            held["cohort"] = "original_four_test_days_now_inspected"
            held["fold"] = -1
            combined = pd.concat([held, *validation_parts], ignore_index=True)
            combined["variant"] = variant
            assert combined["timestamp_utc"].is_unique
            predictions.append(combined)
    all_predictions = pd.concat(predictions, ignore_index=True)
    summaries, per_day, per_interval, action_results, changes = [], [], [], [], []
    actions = pure_actions(intervals, events)
    for (variant, cohort), rows in all_predictions.groupby(["variant", "cohort"]):
        identity = {"variant": variant, "cohort": cohort}
        scopes = {
            "all_known": rows,
            "occupied_known": rows[rows["occupancy_count"].gt(0)],
            "empty_known": rows[rows["occupancy_count"].eq(0)],
            "occupied_2min_into_known_state": rows[rows["occupancy_count"].gt(0) & rows["known_state_age_min"].ge(2)],
        }
        for scope, subset in scopes.items():
            summaries.append({**identity, "scope": scope, **summarize(subset)})
        for day, subset in rows[rows["occupancy_count"].gt(0)].groupby("day"):
            per_day.append({**identity, "day": day, **summarize(subset)})
        for interval_id, subset in rows[rows["door_label"].notna()].groupby("door_interval"):
            per_interval.append({**identity, "interval_id": interval_id, "day": subset["day"].iloc[0],
                                 "people": subset["occupancy_count"].iloc[0], **summarize(subset)})
        results, sensor_changes = diagnose_actions(rows, actions)
        action_results.extend({**identity, **result} for result in results)
        changes.extend({**identity, **result} for result in sensor_changes)
    summary = pd.DataFrame(summaries)
    action_table = pd.DataFrame(action_results)
    for name, table in [("state_metrics.csv", summary), ("per_day_occupied.csv", pd.DataFrame(per_day)), ("per_interval.csv", pd.DataFrame(per_interval)), ("pure_door_actions.csv", action_table), ("sensor_changes_around_actions.csv", pd.DataFrame(changes))]:
        table.to_csv(destination / name, index=False)
    (destination / "fold_audit.json").write_text(json.dumps(fold_audit, indent=2), encoding="utf-8")
    saved_columns = ["timestamp_utc", "SEQ", "day", "door_label", "door_interval", "occupancy_count", "known_state_age_min", "prediction", "score", "cohort", "fold", "variant"]
    all_predictions[saved_columns].to_csv(destination / "predictions.csv.gz", index=False)
    original_summary = summary[(summary["variant"] == "original_training") & (summary["scope"] == "occupied_known") & (summary["cohort"] == "original_four_test_days_now_inspected")].iloc[0]
    original_actions = action_table[(action_table["variant"] == "original_training") & (action_table["cohort"] == "original_four_test_days_now_inspected")]
    document = [f"""<!doctype html><html><head><meta charset='utf-8'><title>Door model diagnosis</title>
<style>body{{font:15px/1.5 system-ui;margin:28px;background:#f5f7fb;color:#172235}}main{{max-width:1450px;margin:auto}}section{{background:white;padding:20px;margin:20px 0;border:1px solid #dce3ec;border-radius:10px}}table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ccd5df;padding:6px}}.scroll{{overflow:auto}}.note{{background:#fff4d6;padding:14px}}</style></head><body><main>
<h1>Does the door model recognize door changes while people stay inside?</h1>
<section><h2>Original model: four original test days</h2><p>On known occupied periods, {original_summary['closed_recall']:.1%} of closed readings and {original_summary['open_recall']:.1%} of open readings are recognized. These are correlated 30-second readings, NOT percentages of successful door actions.</p>
<p>Of {len(original_actions)} precisely recorded door-only actions, {int(original_actions['confirmed_within_2min'].sum())} were confirmed within two minutes and {int(original_actions['confirmed_within_5min'].sum())} within five minutes. Confirmation requires three consecutive predictions. Already reporting the new state before the action is not successful detection.</p></section>
<p class='note'>The original model and old results are unchanged. Original test predictions were reproduced exactly. Other-day results are day-excluded development diagnostics for a model already selected using development CV; they are NOT new independent test performance. The occupied-only refit is one fixed exploratory control, not a new validated winner. No live dashboard integration is made.</p>
<section><h2>What the comparisons mean</h2><p>All known = original certain door labels. Occupied known = only periods with people inside. The two-minute subset asks whether errors remain away from the beginning of a continuously known door state; it is not the main score and does not hide transition errors. Empty-room test evidence is tiny and contains only closed-door examples.</p>
<p>False-open fraction means closed readings called open; false-closed fraction means open readings called closed. Wrong-state runs require three consecutive readings. Rates use nominal 30-second cadence and annotated known-state hours, not 24/7 operational false-alarm rates.</p>
<p>The original model learned from both occupied and empty examples. The control learns only from occupied periods, holding the architecture, threshold, features and day splits fixed. This checks one occupancy confound; it does not prove the door can be identified when a room is empty.</p><div class='scroll'>"""]
    document.append(summary.round(4).to_html(index=False) + "</div></section>")
    document.append("<section><h2>Precisely recorded actions with unchanged occupant count</h2><p>Entry/exit and outside-door closure actions are excluded. Physical action timing has approximately reading-scale uncertainty. Analysis stops at the next labeled interval boundary or ten minutes, whichever comes first. Sensor before/after differences are descriptive, not causal attribution or live prediction features.</p><div class='scroll'>" + action_table.round(3).to_html(index=False) + "</div></section>")
    document.append("<section><h2>Occupied periods by day</h2><div class='scroll'>" + pd.DataFrame(per_day).round(4).to_html(index=False) + "</div></section>")
    for number, day in enumerate(protocol["test_days"]):
        rows = all_predictions[(all_predictions["variant"] == "original_training") & all_predictions["day"].eq(day)]
        image_name = f"door_errors_{day}.png"
        figure = plot_day(rows, events, day, destination / image_name)
        document.append(f"<section><h2>{html.escape(day)}</h2><p>Blue: recorded state; orange: predicted state; red dots: wrong known readings. No recorded blue state means unknown, not evidence that the prediction is wrong. Dotted vertical lines mark all recorded actions, including entry/exit, not only the pure door actions in the table. The open score is not a calibrated probability; the dashed 0.5 line is the fixed decision threshold. Local times use Asia/Nicosia.</p><p><a href='{image_name}'>Open PNG</a></p>")
        document.append(figure.to_html(full_html=False, include_plotlyjs=number == 0) + "</section>")
    document.append("<section><h2>Interpretation limits</h2><p>A model may follow slow room conditions yet miss a newly opened door. Uncontrolled HVAC, corridor conditions and sensor response can also change readings. Neither a sensor shift nor a classification score measures ventilation rate or proves causation. Compare action-level speed and persistent wrong states before deciding whether any inferred door indicator is justified. Independent validation requires new complete sessions.</p></section></main></body></html>")
    (destination / "index.html").write_text("".join(document), encoding="utf-8")
    output_manifest = {"status": "complete", "models_deployed": False, "outputs": {path.name: checksum(path) for path in destination.iterdir()}}
    (destination / "manifest.json").write_text(json.dumps(output_manifest, indent=2), encoding="utf-8")
    print(summary[summary["scope"].eq("occupied_known")].to_string(index=False), flush=True)
    print(original_actions[["event_id", "new_state", "status", "confirmation_seconds"]].to_string(index=False), flush=True)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
