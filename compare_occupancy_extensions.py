import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_occupancy_revisions import SCENARIOS, add_change_features, evaluate_rows, revised_intervals, transition_results
from download_experiment_data import SENSOR_FIELDS
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import fit_pipeline, make_features


def add_extra_sensors(frame, sources):
    extra_metrics = ["PRESS", "PM1", "PM4", "AX", "AY", "AZ"]
    frames = [pd.read_csv(ROOT / source["csv"], usecols=["created_at", *extra_metrics]) for source in sources]
    raw = pd.concat(frames, ignore_index=True).drop_duplicates("created_at")
    raw["timestamp_utc"] = pd.to_datetime(raw.pop("created_at"), format="mixed", utc=True)
    result = frame.merge(raw, on="timestamp_utc", how="left", validate="one_to_one")
    columns = []
    for metric in extra_metrics:
        result[metric] = pd.to_numeric(result[metric], errors="coerce")
        columns.append(metric)
        for minutes in [1, 5]:
            name = f"{metric}__minus_mean_{minutes}min"
            result[name] = np.nan
            for _, segment in result.groupby("history_start_utc", sort=False):
                means = segment.set_index("timestamp_utc")[metric].rolling(f"{minutes}min", min_periods=1).mean()
                result.loc[segment.index, name] = segment[metric].to_numpy() - means.to_numpy()
            columns.append(name)
    return result, columns


def main():
    destination = ROOT / "models/occupancy_extensions_v1"
    if destination.exists():
        raise FileExistsError("Extension results already exist; never overwrite them.")
    parent = ROOT / "models/occupancy_sensitivity_v2"
    parent_protocol = json.loads((parent / "protocol.json").read_text(encoding="utf-8"))
    frame, original_features, intervals, events, label_manifest, _ = make_features(ROOT / "data/events/prepared_v1")
    frame, features = add_change_features(frame, original_features["current_and_history"])
    _, frame = revised_intervals(intervals, events, frame)
    frame, extras = add_extra_sensors(frame, label_manifest["reading_sources"])
    actions = events[events["anchor_utc"].ne("") & events["event_type"].isin(["enter", "exit", "leave_temporarily"])]
    frame["near_action"] = False
    for event in actions.to_dict("records"):
        anchor = pd.Timestamp(event["anchor_utc"])
        frame.loc[frame["day"].eq(event["experiment_date"]) & frame["timestamp_utc"].between(anchor - pd.Timedelta(minutes=10), anchor + pd.Timedelta(minutes=10)), "near_action"] = True
    candidates = [
        ("logistic_regression", "changes_near_actions", features["changes"], True),
        ("logistic_regression", "combined_plus_extra_sensors", features["combined"] + extras, False),
        ("random_forest", "combined_plus_extra_sensors", features["combined"] + extras, False),
    ]
    destination.mkdir(parents=True)
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "two_bounded_exploratory_extensions_not_a_new_independent_test",
        "parent_protocol_sha256": checksum(parent / "protocol.json"),
        "folds": parent_protocol["folds"], "candidates": [
            {"model": name, "features": feature_set, "columns": columns, "train_only_within_10_minutes_of_action": local}
            for name, feature_set, columns, local in candidates
        ],
        "window_protocol": "Window restriction affects training rows only; validation uses ALL known labeled rows on excluded days. It does not supply event timing to the model or select easy validation windows.",
        "extra_sensor_protocol": "Add pressure, PM1/PM4 and device acceleration plus current-minus-past-mean features; no ID, SEQ, battery or time-of-day predictors.",
        "script_sha256": checksum(Path(__file__)), "models_deployed": False,
    }
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    comparison, predictions, events_output, fold_counts = [], [], [], []
    with threadpool_limits(limits=2):
        for scenario, evidence in SCENARIOS.items():
            data = frame[frame["label"].notna() & frame["evidence"].isin(evidence)]
            for model_name, feature_set, columns, local in candidates:
                pieces = []
                for fold_number, validation_days in enumerate(parent_protocol["folds"]):
                    training = data[~data["day"].isin(validation_days)]
                    validation = data[data["day"].isin(validation_days)]
                    if local:
                        training = training[training["near_action"]]
                    assert set(training["day"]).isdisjoint(validation["day"])
                    assert training["label"].nunique() == 2
                    fold_counts.append({"scenario": scenario, "model": model_name, "feature_set": feature_set,
                                        "fold": fold_number, "training_rows": len(training), "validation_rows": len(validation)})
                    if validation.empty:
                        continue
                    model = fit_pipeline(model_name, training[columns], training["label"].astype(int))
                    piece = validation[["timestamp_utc", "day", "SEQ", "label", "interval", "evidence", "door_context"]].copy()
                    piece["prediction"] = model.predict(validation[columns])
                    piece["fold"] = fold_number
                    pieces.append(piece)
                oof = pd.concat(pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
                assert len(oof) == len(data) and oof["timestamp_utc"].is_unique
                identity = {"scenario": scenario, "model": model_name, "feature_set": feature_set}
                result = {**identity, **evaluate_rows(oof)}
                comparison.append(result)
                events_output.extend({**identity, **event} for event in transition_results(oof, events))
                for name, value in identity.items():
                    oof[name] = value
                predictions.append(oof)
                print(f"{scenario}: {feature_set}/{model_name}, balanced={result['balanced_accuracy']:.3f}, empty={result['empty_recall']:.3f}, false-empty={result['false_empty_fraction_when_occupied']:.3f}", flush=True)
    results = pd.DataFrame(comparison)
    results.to_csv(destination / "comparison.csv", index=False)
    pd.DataFrame(events_output).to_csv(destination / "event_response.csv", index=False)
    pd.DataFrame(fold_counts).to_csv(destination / "fold_counts.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(destination / "out_of_fold_predictions.csv.gz", index=False)
    document = """<!doctype html><html><head><meta charset='utf-8'><title>Bounded occupancy extensions</title><style>body{font:15px/1.5 system-ui;margin:30px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>
<h1>Short-window training and remaining sensors</h1><p>This is another exploratory comparison on the SAME day-excluded folds, not an independent final evaluation. No models are deployed. All fixed candidates are reported rather than repeatedly changing thresholds until an attractive result appears.</p>
<p>The short-window candidate learns only from known labels within ten minutes before/after an entry or exit, but is evaluated on all known validation readings, including long occupied periods. This tests whether long stable occupied periods were dominating learning, without hiding false positives outside event windows.</p>
<p>The extra-sensor candidates add pressure, PM1/PM4 and device acceleration. Even if scores rise, these are not proof that those signals measure occupancy; a future session is still needed. Battery, device ID and sequence remain excluded.</p><div class='scroll'>"""
    document += results.round(4).to_html(index=False) + "</div></body></html>"
    (destination / "index.html").write_text(document, encoding="utf-8")
    manifest = {"status": "complete", "outputs": {path.name: checksum(path) for path in destination.iterdir()}}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
