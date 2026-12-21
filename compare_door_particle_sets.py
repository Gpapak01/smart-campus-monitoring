import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_door_sensor_selection import action_results, build_long_history, train_predict
from compare_occupancy_revisions import add_change_features
from diagnose_door_model import attach_context, pure_actions, summarize
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import METRICS, make_features


DESTINATION = ROOT / "models/door_particle_sets_v1"
GROUPS = {
    "gas_only": ["VOC", "NOx"],
    "gas_plus_particles": ["VOC", "NOx", "PM2.5", "PM10"],
    "gas_plus_pm25": ["VOC", "NOx", "PM2.5"],
    "gas_plus_pm1": ["VOC", "NOx", "PM1"],
    "gas_plus_pm1_pm25": ["VOC", "NOx", "PM1", "PM2.5"],
    "gas_plus_pm1_pm25_pm10": ["VOC", "NOx", "PM1", "PM2.5", "PM10"],
}
DEPENDENCIES = [
    "compare_door_sensor_selection.py", "compare_door_gas_additions.py",
    "compare_occupancy_revisions.py", "diagnose_door_model.py",
    "plot_experiment_events.py", "prepare_experiment_labels.py", "train_experiment_models.py",
]


def build_particle_history(readings, metric):
    frame = readings.copy()
    frame["day"] = frame.timestamp_utc.dt.strftime("%Y-%m-%d")
    invalid = frame[METRICS].isna().any(axis=1)
    invalid |= ~frame.BME_T.between(-40, 85) | ~frame.SEN_T.between(-40, 85)
    invalid |= ~frame.BME_H.between(0, 100) | ~frame.SEN_H.between(0, 100)
    invalid |= frame[["PM2.5", "PM10"]].lt(0).any(axis=1)
    sen_columns = ["PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx", "SEN_T", "SEN_H"]
    invalid |= frame[sen_columns].eq(0).all(axis=1)
    invalid |= ~np.isfinite(frame[metric]) | frame[metric].lt(0)
    breaks = frame.timestamp_utc.diff().dt.total_seconds().gt(45) | frame.day.ne(frame.day.shift())
    breaks |= invalid | invalid.shift(fill_value=True)
    pieces = []
    maximum_lag_error = 0.0
    for _, segment in frame[~invalid].groupby(breaks.cumsum()[~invalid]):
        values = segment.set_index("timestamp_utc")[metric]
        times = values.index
        ready = (times - times[0]).total_seconds() >= 900
        if not ready.any():
            continue
        features = {"current": values}
        for minutes in [1, 5, 10, 15]:
            features[f"mean_{minutes}min"] = values.rolling(f"{minutes}min", min_periods=2).mean()
        for minutes in [5, 15]:
            features[f"std_{minutes}min"] = values.rolling(f"{minutes}min", min_periods=2).std()
        lags = {}
        for minutes in [5, 10, 15]:
            targets = times - pd.Timedelta(minutes=minutes)
            positions = times.searchsorted(targets, side="right") - 1
            safe_positions = np.maximum(positions, 0)
            errors = (targets - times[safe_positions]).total_seconds().to_numpy()
            valid = (positions >= 0) & (errors >= 0) & (errors <= 45)
            lagged = values.iloc[safe_positions].copy()
            lagged.index = times
            lagged.loc[~valid] = np.nan
            assert (times[safe_positions][valid] <= targets[valid]).all()
            maximum_lag_error = max(maximum_lag_error, float(errors[valid].max()) if valid.any() else 0)
            lags[minutes] = lagged
            features[f"delta_{minutes}min"] = values - lagged
        features["recent_5min_rate"] = (values - lags[5]) / 5
        features["preceding_5min_rate"] = (lags[5] - lags[10]) / 5
        features["rate_change"] = features["recent_5min_rate"] - features["preceding_5min_rate"]
        pieces.append(pd.DataFrame({f"long__{metric}__{name}": series for name, series in features.items()}).loc[ready])
    output = pd.concat(pieces).sort_index() if pieces else pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp_utc", tz="UTC"))
    assert output.index.is_unique
    return output, maximum_lag_error


def select_candidate(scores, candidates, particle_only=False):
    eligible = scores[scores.candidate.isin(GROUPS)].copy()
    if particle_only:
        eligible = eligible[eligible.candidate.ne("gas_only")]
    ranking = eligible.groupby("candidate").balanced_accuracy.mean().reset_index(name="selection_score")
    ranking["feature_count"] = ranking.candidate.map(lambda name: len(candidates[name]))
    ranking = ranking.sort_values(["selection_score", "feature_count", "candidate"], ascending=[False, True, True])
    return ranking.iloc[0].candidate, ranking


def check_history():
    times = pd.date_range("2026-10-20T23:20:00Z", periods=180, freq="30s")
    readings = pd.DataFrame({"timestamp_utc": times})
    for metric_number, metric in enumerate([*METRICS, "PM1", "PM4"]):
        readings[metric] = 10 + metric_number + np.sin(np.arange(len(times)) / 9)
    readings.loc[42, "VOC"] = np.nan
    readings.loc[120:, "timestamp_utc"] += pd.Timedelta(minutes=3)
    expected, _, _ = build_long_history(readings)
    reproduced, lag_error = build_particle_history(readings, "PM2.5")
    pd.testing.assert_frame_equal(reproduced, expected[reproduced.columns])
    added, _ = build_particle_history(readings, "PM1")
    assert len(added.columns) == 13
    for length in [40, 79, 119, 160]:
        prefix, _ = build_particle_history(readings.iloc[:length], "PM1")
        pd.testing.assert_frame_equal(prefix, added.loc[added.index <= readings.timestamp_utc.iloc[length - 1]])
    changed = readings.copy()
    changed.loc[160:, "PM1"] += 1000
    future_changed, _ = build_particle_history(changed, "PM1")
    pd.testing.assert_frame_equal(added.loc[added.index < times[160]], future_changed.loc[future_changed.index < times[160]])
    invalid = readings.copy()
    invalid.loc[100, "PM1"] = -1
    invalid_history, _ = build_particle_history(invalid, "PM1")
    invalid_time = invalid.timestamp_utc.iloc[100]
    assert not invalid_history.index.to_series().between(invalid_time, invalid_time + pd.Timedelta(minutes=15)).any()
    assert lag_error <= 45
    print("History checks passed: original-feature equivalence, 13 PM1 features, prefix/future invariance, gap/day/invalid resets.", flush=True)


def verify_parent():
    parent = ROOT / "models/door_gas_additions_v1"
    manifest = json.loads((parent / "manifest.json").read_text())
    protocol = json.loads((parent / "protocol.json").read_text())
    for name, digest in manifest["outputs"].items():
        assert checksum(parent / name) == digest, name
    for name, digest in {**protocol["source_hashes"], **protocol["dependency_hashes"]}.items():
        assert checksum(ROOT / name) == digest, name
    assert checksum(ROOT / "compare_door_gas_additions.py") == protocol["script_sha256"]
    protected = set(protocol["source_hashes"]) | set(DEPENDENCIES)
    protected.update(str(path.relative_to(ROOT)) for path in parent.iterdir() if path.is_file())
    return parent, protocol, {name: checksum(ROOT / name) for name in sorted(protected)}


def prepare_inputs(parent, parent_protocol):
    frame, original_features, intervals, events, _, _ = make_features(ROOT / "data/events/prepared_v1")
    frame = attach_context(frame, intervals)
    frame, original_sets = add_change_features(frame, original_features["current_and_history"])
    _, readings, _, _ = load_inputs(ROOT / "data/events/prepared_v1")
    history, long_columns, lag_error = build_long_history(readings)
    particle_check, _ = build_particle_history(readings, "PM2.5")
    pd.testing.assert_frame_equal(particle_check, history[particle_check.columns])
    pm1_history, pm1_lag_error = build_particle_history(readings, "PM1")
    history = history.join(pm1_history, how="left", validate="one_to_one")
    long_columns["PM1"] = pm1_history.columns.tolist()
    frame = frame.merge(history.reset_index(), on="timestamp_utc", how="inner", validate="one_to_one")
    candidates = {name: [column for metric in metrics for column in long_columns[metric]] for name, metrics in GROUPS.items()}
    parent_columns = sorted({column for columns in parent_protocol["candidates"].values() for column in columns})
    frame = frame[frame[parent_columns].notna().all(axis=1)].copy()
    known = frame[frame.door_label.notna()].copy()
    all_columns = sorted({column for columns in candidates.values() for column in columns})
    known[all_columns] = known[all_columns].astype(float)
    assert np.isfinite(known[all_columns].to_numpy(dtype=float)).all(), "PM1 must not change the original eligible cohort."
    assert len(known) == parent_protocol["known_rows"] == 7148
    assert set(known.day) == set(parent_protocol["development_days"] + parent_protocol["benchmark_days"])
    parent_predictions = pd.read_csv(parent / "predictions.csv.gz")
    parent_predictions["timestamp_utc"] = pd.to_datetime(parent_predictions.timestamp_utc, format="mixed", utc=True)
    reference = parent_predictions[parent_predictions.candidate.eq("gas_only")]
    matched = known.merge(reference, on="timestamp_utc", suffixes=("", "_parent"), validate="one_to_one")
    assert len(matched) == len(known) == len(reference)
    for column in ["door_label", "occupancy_count", "day"]:
        assert matched[column].equals(matched[f"{column}_parent"]), column
    assert set(original_sets["combined"]) <= set(frame)
    return known, candidates, intervals, events, parent_predictions, len(readings), max(lag_error, pm1_lag_error)


def evaluate(known, candidates, protocol, destination):
    pieces, choices, audit = [], [], []
    with threadpool_limits(limits=2):
        for fold_number, excluded in enumerate(protocol["outer_folds"]):
            training_days = sorted(set(protocol["development_days"]) - set(excluded))
            training = known[known.day.isin(training_days)]
            validation = known[known.day.isin(excluded)]
            inner_rows = []
            for inner_fold in range(3):
                inner_days = training_days[inner_fold::3]
                inner_training = training[~training.day.isin(inner_days)]
                inner_validation = training[training.day.isin(inner_days)]
                assert set(inner_training.day).isdisjoint(inner_validation.day)
                assert set(excluded).isdisjoint(set(inner_training.day) | set(inner_validation.day))
                for name, columns in candidates.items():
                    _, predictions = train_predict(inner_training, inner_validation, columns)
                    inner_rows.append({"outer_fold": fold_number, "inner_fold": inner_fold, "candidate": name, **summarize(predictions)})
                audit.append({"outer_fold": fold_number, "inner_fold": inner_fold, "excluded_days": excluded,
                              "training_days": sorted(inner_training.day.unique()), "validation_days": sorted(inner_validation.day.unique())})
            selected, ranking = select_candidate(pd.DataFrame(inner_rows), candidates)
            pd.DataFrame(inner_rows).to_csv(destination / f"inner_scores_fold{fold_number}.csv", index=False)
            ranking.to_csv(destination / f"inner_ranking_fold{fold_number}.csv", index=False)
            choices.append({"outer_fold": fold_number, "excluded_days": excluded, "selected_candidate": selected})
            for name, columns in candidates.items():
                _, predictions = train_predict(training, validation, columns)
                predictions = predictions.assign(candidate=name, selected_source=name, fold=fold_number, cohort="development_outer_CV_already_inspected")
                pieces.append(predictions)
                if name == selected:
                    pieces.append(predictions.assign(candidate="nested_selected_particle_candidate"))
            print(f"Outer fold {fold_number}: training-only choice {selected}", flush=True)
        outer = pd.concat(pieces, ignore_index=True)
        scores = pd.DataFrame([{"candidate": name, "fold": fold, **summarize(rows)}
                               for (name, fold), rows in outer[outer.candidate.isin(GROUPS)].groupby(["candidate", "fold"])])
        final_name, final_ranking = select_candidate(scores, candidates)
        particle_name, particle_ranking = select_candidate(scores, candidates, particle_only=True)
        final_ranking.to_csv(destination / "final_development_ranking.csv", index=False)
        particle_ranking.to_csv(destination / "particle_development_ranking.csv", index=False)
        selection = {"outer_choices": choices, "final_training_only_choice": final_name,
                     "particle_training_only_choice": particle_name, "chosen_before_benchmark_predictions": True,
                     "benchmark_already_inspected": True}
        (destination / "selection_before_benchmark.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        training = known[known.day.isin(protocol["development_days"])]
        benchmark = known[known.day.isin(protocol["benchmark_days"])]
        for name, columns in candidates.items():
            pipeline, predictions = train_predict(training, benchmark, columns)
            predictions = predictions.assign(candidate=name, selected_source=name, fold=-1, cohort="original_four_benchmark_days_already_inspected")
            pieces.append(predictions)
            if name == final_name:
                pieces.append(predictions.assign(candidate="nested_selected_particle_candidate"))
            joblib.dump({"pipeline": pipeline, "feature_columns": columns, "candidate": name,
                         "purpose": "Exploratory door-state model, not deployed", "protocol": protocol}, destination / f"exploratory_{name}.joblib")
    pd.DataFrame(audit).to_json(destination / "nested_fold_audit.json", orient="records", indent=2)
    return pd.concat(pieces, ignore_index=True), selection, final_ranking


def write_results(predictions, intervals, events, destination):
    state_rows, day_rows, action_rows = [], [], []
    actions = pure_actions(intervals, events)
    for (name, cohort), subset in predictions.groupby(["candidate", "cohort"]):
        for scope, rows in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
            state_rows.append({"candidate": name, "cohort": cohort, "scope": scope, **summarize(rows)})
        for day, rows in subset.groupby("day"):
            day_rows.append({"candidate": name, "cohort": cohort, "day": day, **summarize(rows)})
        action_rows.extend({"candidate": name, "cohort": cohort, **row} for row in action_results(subset, actions))
    states, daily, details = pd.DataFrame(state_rows), pd.DataFrame(day_rows), pd.DataFrame(action_rows)
    states.to_csv(destination / "state_metrics.csv", index=False)
    daily.to_csv(destination / "per_day_metrics.csv", index=False)
    details.to_csv(destination / "action_details.csv", index=False)
    action_summary = details.groupby(["candidate", "cohort"]).agg(
        actions=("event_id", "size"), within_2min=("confirmed_2min", "sum"), within_5min=("confirmed_5min", "sum"),
        within_10min=("confirmed_10min", "sum"), within_15min=("confirmed_15min", "sum"),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum()),
    ).reset_index()
    action_summary.to_csv(destination / "action_summary.csv", index=False)
    comparisons = []
    for reference_name in ["gas_only", "gas_plus_particles"]:
        reference = daily[daily.candidate.eq(reference_name)].set_index("day")
        for row in daily.itertuples():
            reference_score = reference.loc[row.day, "balanced_accuracy"]
            comparisons.append({"candidate": row.candidate, "reference": reference_name, "cohort": row.cohort,
                                "day": row.day, "reference_balanced_accuracy": reference_score,
                                "candidate_balanced_accuracy": row.balanced_accuracy,
                                "difference": row.balanced_accuracy - reference_score})
    pd.DataFrame(comparisons).to_csv(destination / "paired_day_comparison.csv", index=False)
    equal_day = daily.groupby(["candidate", "cohort"]).agg(
        total_days=("day", "size"), two_state_days=("balanced_accuracy", "count"),
        mean_day_balanced_accuracy=("balanced_accuracy", "mean"), min_day_balanced_accuracy=("balanced_accuracy", "min"),
    ).reset_index()
    equal_day.to_csv(destination / "equal_day_summary.csv", index=False)
    predictions.to_csv(destination / "predictions.csv.gz", index=False)
    return states, daily, action_summary, equal_day


def main():
    parser = argparse.ArgumentParser(description="Fixed six-candidate door particle comparison; never overwrites existing results.")
    parser.add_argument("--check-only", action="store_true", help="Check synthetic history and frozen input compatibility without fitting or writing results.")
    arguments = parser.parse_args()
    if not arguments.check_only and DESTINATION.exists():
        raise FileExistsError(f"Existing results are preserved: {DESTINATION}")
    check_history()
    parent, parent_protocol, before_hashes = verify_parent()
    known, candidates, intervals, events, parent_predictions, raw_count, lag_error = prepare_inputs(parent, parent_protocol)
    print(f"Input checks passed: {raw_count} archived raw rows; {len(known)} unchanged labelled rows; features { {name: len(columns) for name, columns in candidates.items()} }", flush=True)
    if arguments.check_only:
        assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
        return
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
        "purpose": "Four pre-agreed particle variants versus two unchanged gas references; no PM4 sweep or further subset search",
        "groups": GROUPS, "candidates": candidates, "feature_counts": {name: len(columns) for name, columns in candidates.items()},
        "classifier": parent_protocol["classifier"], "history": parent_protocol["history"],
        "outer_folds": parent_protocol["outer_folds"], "development_days": parent_protocol["development_days"],
        "benchmark_days": parent_protocol["benchmark_days"], "known_rows": len(known), "raw_unique_readings": raw_count,
        "selection": "Unchanged mean-fold all-known balanced accuracy; ties fewer features then name. Nested inner three-fold grouped-day selection among six candidates. Final and particle-only ranks saved before benchmark predictions.",
        "fairness": "Exactly the original 7148 labelled timestamps and labels. Same causal 13-feature representation per measurement; added PM1 history verified against original implementation using PM2.5, plus synthetic prefix/future tests. Existing two references must reproduce all predictions and scores.",
        "limitation": "All eighteen dates repeatedly inspected; exploratory grouped-day comparison, NOT new independent, chronological or cross-room validation. More candidates increase selection uncertainty. Selection rule is not changed after seeing benchmark results.",
        "scope_limit": "No occupancy retraining, calendar/background features, new algorithm, threshold/smoothing tuning, ratio/coarse-difference feature, firmware or dashboard deployment.",
        "lag_max_target_error_seconds": lag_error, "source_hashes": before_hashes,
        "script_sha256": checksum(Path(__file__)), "dependency_hashes": {name: checksum(ROOT / name) for name in DEPENDENCIES},
    }
    DESTINATION.mkdir()
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    predictions, selection, ranking = evaluate(known, candidates, protocol, DESTINATION)
    assert not predictions.duplicated(["candidate", "timestamp_utc"]).any()
    assert predictions.groupby("candidate").size().eq(len(known)).all()
    for name in ["gas_only", "gas_plus_particles"]:
        matched = predictions[predictions.candidate.eq(name)].merge(
            parent_predictions[parent_predictions.candidate.eq(name)], on="timestamp_utc", suffixes=("", "_parent"), validate="one_to_one")
        assert len(matched) == len(known)
        for column in ["prediction", "cohort", "fold", "door_label"]:
            assert matched[column].equals(matched[f"{column}_parent"]), (name, column)
        np.testing.assert_allclose(matched.score, matched.score_parent, rtol=0, atol=1e-10)
    states, daily, actions, equal_day = write_results(predictions, intervals, events, DESTINATION)
    primary = states[states.scope.eq("all_known")]
    columns = ["candidate", "accuracy", "balanced_accuracy", "closed_recall", "open_recall",
               "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Door particle combinations</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                "<h1>Fixed particle-combination check: board 0036, door state</h1>",
                "<p>Every candidate retains VOC+NOx. Same balanced logistic regression, past-only history, labels and day folds. Four new combinations and two unchanged references. No new independent test or live deployment. Tables show fractions, not percentages; scores are not calibrated probabilities.</p>",
                f"<p>Development-only final choice: <b>{html.escape(selection['final_training_only_choice'])}</b>. Particle-only choice: <b>{html.escape(selection['particle_training_only_choice'])}</b>. Recorded before calculating the old benchmark predictions.</p>",
                "<h2>Fourteen development dates: all known states</h2><div class='scroll'>",
                primary[primary.cohort.str.startswith("development")][columns].round(4).to_html(index=False), "</div>",
                "<h2>Four old benchmark dates, already inspected</h2><div class='scroll'>",
                primary[primary.cohort.str.startswith("original")][columns].round(4).to_html(index=False), "</div>",
                "<h2>Pre-benchmark development ranking</h2>", ranking.round(4).to_html(index=False),
                "<h2>Equal-day scores</h2><p>Only dates with both known states have defined daily balanced accuracy; all dates remain in the pooled tables.</p>", equal_day.round(4).to_html(index=False),
                "<h2>Action timing</h2><p>Three readings confirm, limited by interval end or fifteen minutes. Already predicting the desired state before the action is not successful detection. Wrong-state runs are per hour of corresponding labelled truth, not validated real-world alarms.</p><div class='scroll'>",
                actions.to_html(index=False), "</div><h2>Per-day results</h2><div class='scroll'>", daily.round(4).to_html(index=False),
                "</div><p>Small differences on repeatedly used dates do not establish superiority. Review per-day consistency, both-state recall, false-state behavior and delay before changing references. Do not select by the largest benchmark percentage.</p></body></html>"]
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "parent_references_reproduced": True, "synthetic_history_checks_passed": True,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(primary[primary.cohort.str.startswith("development")][columns].round(4).to_string(index=False), flush=True)
    print("Final training-only choice:", selection["final_training_only_choice"], flush=True)
    print("Particle training-only choice:", selection["particle_training_only_choice"], flush=True)


if __name__ == "__main__":
    main()
