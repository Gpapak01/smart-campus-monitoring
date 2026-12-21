import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_door_particle_sets import check_history, prepare_inputs, verify_parent
from compare_door_sensor_selection import action_results, train_predict
from diagnose_door_model import pure_actions, summarize
from prepare_experiment_labels import LOCAL_ZONE, ROOT, checksum


DESTINATION = ROOT / "models/door_time_context_v1"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CLOCK_COLUMNS = ["clock_sin", "clock_cos", *[f"weekday_{name}" for name in WEEKDAYS]]
REFERENCES = ["gas_only", "gas_plus_pm1_pm25_pm10"]
SENSOR_CANDIDATES = [*REFERENCES, *[f"{name}_with_time" for name in REFERENCES]]
CONTROL = "time_only"
SELECTED = "nested_selected_sensor_candidate"


def add_time_context(frame):
    if frame.timestamp_utc.dt.tz is None:
        raise ValueError("Time context requires timezone-aware timestamps.")
    result = frame.copy()
    local = result.timestamp_utc.dt.tz_convert(LOCAL_ZONE)
    seconds = local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second + local.dt.microsecond / 1e6
    result["clock_sin"] = np.sin(2 * np.pi * seconds / 86400)
    result["clock_cos"] = np.cos(2 * np.pi * seconds / 86400)
    for day_number, name in enumerate(WEEKDAYS):
        result[f"weekday_{name}"] = local.dt.dayofweek.eq(day_number).astype(float)
    return result


def check_time_context():
    timestamps = ["2026-10-20T09:00:00Z", "2026-10-27T10:00:00Z",
                  "2026-10-25T00:30:00Z", "2026-10-25T01:30:00Z",
                  "2026-11-01T21:59:00Z", "2026-11-01T22:00:00Z"]
    frame = pd.DataFrame({"timestamp_utc": pd.to_datetime(timestamps, utc=True)})
    output = add_time_context(frame)
    np.testing.assert_array_equal(output.loc[0, CLOCK_COLUMNS].to_numpy(dtype=float), output.loc[1, CLOCK_COLUMNS].to_numpy(dtype=float))
    np.testing.assert_array_equal(output.loc[2, CLOCK_COLUMNS].to_numpy(dtype=float), output.loc[3, CLOCK_COLUMNS].to_numpy(dtype=float))
    assert output.loc[0, "weekday_Tuesday"] == 1
    assert output.loc[4, "weekday_Sunday"] == 1 and output.loc[5, "weekday_Monday"] == 1
    assert np.linalg.norm(output.loc[4, CLOCK_COLUMNS[:2]].to_numpy(dtype=float) - output.loc[5, CLOCK_COLUMNS[:2]].to_numpy(dtype=float)) < 0.005
    np.testing.assert_allclose(output[CLOCK_COLUMNS[:2]].pow(2).sum(axis=1), 1)
    np.testing.assert_array_equal(output[CLOCK_COLUMNS[2:]].sum(axis=1), np.ones(len(frame)))
    pd.testing.assert_frame_equal(add_time_context(frame.iloc[:3]), output.iloc[:3])
    changed = frame.copy()
    changed.loc[3:, "timestamp_utc"] += pd.Timedelta(days=2)
    pd.testing.assert_frame_equal(add_time_context(changed).iloc[:3], output.iloc[:3])
    try:
        add_time_context(frame.assign(timestamp_utc=frame.timestamp_utc.dt.tz_localize(None)))
    except ValueError:
        pass
    else:
        raise AssertionError("Naive timestamps must be rejected.")
    print("Time checks passed: Cyprus timezone/DST, repeated local hour, weekday encoding, midnight continuity, prefix invariance and naive-time rejection.", flush=True)


def load_frozen_inputs():
    old_parent, old_protocol, before_hashes = verify_parent()
    parent = ROOT / "models/door_particle_sets_v1"
    protocol = json.loads((parent / "protocol.json").read_text())
    manifest = json.loads((parent / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        assert checksum(parent / name) == digest, name
    for name, digest in {**protocol["source_hashes"], **protocol["dependency_hashes"]}.items():
        assert checksum(ROOT / name) == digest, name
    assert checksum(ROOT / "compare_door_particle_sets.py") == protocol["script_sha256"]
    known, particle_candidates, intervals, events, _, raw_count, lag_error = prepare_inputs(old_parent, old_protocol)
    known = add_time_context(known)
    candidates = {name: particle_candidates[name] for name in REFERENCES}
    candidates.update({f"{name}_with_time": particle_candidates[name] + CLOCK_COLUMNS for name in REFERENCES})
    candidates[CONTROL] = CLOCK_COLUMNS
    assert list(candidates) == [*SENSOR_CANDIDATES, CONTROL]
    all_columns = sorted({column for columns in candidates.values() for column in columns})
    assert np.isfinite(known[all_columns].to_numpy(dtype=float)).all()
    parent_predictions = pd.read_csv(parent / "predictions.csv.gz")
    parent_predictions["timestamp_utc"] = pd.to_datetime(parent_predictions.timestamp_utc, format="mixed", utc=True)
    for name in REFERENCES:
        reference = parent_predictions[parent_predictions.candidate.eq(name)]
        matched = known.merge(reference, on="timestamp_utc", suffixes=("", "_parent"), validate="one_to_one")
        assert len(matched) == len(known) == len(reference) == protocol["known_rows"] == 7148
        for column in ["day", "door_label", "occupancy_count"]:
            assert matched[column].equals(matched[f"{column}_parent"]), (name, column)
    for path in [*parent.iterdir(), ROOT / "compare_door_particle_sets.py"]:
        if path.is_file():
            before_hashes[str(path.relative_to(ROOT))] = checksum(path)
    return known, candidates, intervals, events, parent_predictions, protocol, before_hashes, raw_count, lag_error


def select_candidate(scores, candidates):
    eligible = scores[scores.candidate.isin(SENSOR_CANDIDATES)]
    ranking = eligible.groupby("candidate").balanced_accuracy.mean().reset_index(name="selection_score")
    ranking["feature_count"] = ranking.candidate.map(lambda name: len(candidates[name]))
    ranking = ranking.sort_values(["selection_score", "feature_count", "candidate"], ascending=[False, True, True])
    return ranking.iloc[0].candidate, ranking


def evaluate(known, candidates, protocol):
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
                for name in SENSOR_CANDIDATES:
                    _, predictions = train_predict(inner_training, inner_validation, candidates[name])
                    inner_rows.append({"outer_fold": fold_number, "inner_fold": inner_fold, "candidate": name, **summarize(predictions)})
                audit.append({"outer_fold": fold_number, "inner_fold": inner_fold, "excluded_days": excluded,
                              "training_days": sorted(inner_training.day.unique()), "validation_days": sorted(inner_validation.day.unique())})
            selected, ranking = select_candidate(pd.DataFrame(inner_rows), candidates)
            pd.DataFrame(inner_rows).to_csv(DESTINATION / f"inner_scores_fold{fold_number}.csv", index=False)
            ranking.to_csv(DESTINATION / f"inner_ranking_fold{fold_number}.csv", index=False)
            choices.append({"outer_fold": fold_number, "excluded_days": excluded, "selected_candidate": selected})
            for name, columns in candidates.items():
                _, predictions = train_predict(training, validation, columns)
                predictions = predictions.assign(candidate=name, selected_source=name, fold=fold_number, cohort="development_outer_CV_already_inspected")
                pieces.append(predictions)
                if name == selected:
                    pieces.append(predictions.assign(candidate=SELECTED))
            print(f"Outer fold {fold_number}: training-only choice {selected}", flush=True)
        outer = pd.concat(pieces, ignore_index=True)
        scores = pd.DataFrame([{"candidate": name, "fold": fold, **summarize(rows)}
                               for (name, fold), rows in outer[outer.candidate.isin(SENSOR_CANDIDATES)].groupby(["candidate", "fold"])])
        final_name, final_ranking = select_candidate(scores, candidates)
        final_ranking.to_csv(DESTINATION / "final_development_ranking.csv", index=False)
        selection = {"outer_choices": choices, "final_training_only_choice": final_name,
                     "chosen_before_benchmark_predictions": True, "benchmark_already_inspected": True,
                     "time_only_excluded_from_sensor_selection": True}
        (DESTINATION / "selection_before_benchmark.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        training = known[known.day.isin(protocol["development_days"])]
        benchmark = known[known.day.isin(protocol["benchmark_days"])]
        for name, columns in candidates.items():
            pipeline, predictions = train_predict(training, benchmark, columns)
            predictions = predictions.assign(candidate=name, selected_source=name, fold=-1, cohort="original_four_benchmark_days_already_inspected")
            pieces.append(predictions)
            if name == final_name:
                pieces.append(predictions.assign(candidate=SELECTED))
            joblib.dump({"pipeline": pipeline, "feature_columns": columns, "candidate": name,
                         "purpose": "Exploratory door-state model, not deployed", "protocol": protocol}, DESTINATION / f"exploratory_{name}.joblib")
    pd.DataFrame(audit).to_json(DESTINATION / "nested_fold_audit.json", orient="records", indent=2)
    return pd.concat(pieces, ignore_index=True), selection, final_ranking


def write_results(predictions, intervals, events):
    state_rows, day_rows, action_rows = [], [], []
    actions = pure_actions(intervals, events)
    for (name, cohort), subset in predictions.groupby(["candidate", "cohort"]):
        for scope, rows in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
            state_rows.append({"candidate": name, "cohort": cohort, "scope": scope, **summarize(rows)})
        for day, rows in subset.groupby("day"):
            day_rows.append({"candidate": name, "cohort": cohort, "day": day, **summarize(rows)})
        action_rows.extend({"candidate": name, "cohort": cohort, **row} for row in action_results(subset, actions))
    states, daily, details = pd.DataFrame(state_rows), pd.DataFrame(day_rows), pd.DataFrame(action_rows)
    states.to_csv(DESTINATION / "state_metrics.csv", index=False)
    daily.to_csv(DESTINATION / "per_day_metrics.csv", index=False)
    details.to_csv(DESTINATION / "action_details.csv", index=False)
    action_summary = details.groupby(["candidate", "cohort"]).agg(
        actions=("event_id", "size"), within_2min=("confirmed_2min", "sum"), within_5min=("confirmed_5min", "sum"),
        within_10min=("confirmed_10min", "sum"), within_15min=("confirmed_15min", "sum"),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum()),
    ).reset_index()
    action_summary.to_csv(DESTINATION / "action_summary.csv", index=False)
    equal_day = daily.groupby(["candidate", "cohort"]).agg(
        total_days=("day", "size"), two_state_days=("balanced_accuracy", "count"),
        mean_day_balanced_accuracy=("balanced_accuracy", "mean"), min_day_balanced_accuracy=("balanced_accuracy", "min"),
    ).reset_index()
    equal_day.to_csv(DESTINATION / "equal_day_summary.csv", index=False)
    comparisons = []
    for reference_name in [*REFERENCES, CONTROL]:
        reference = daily[daily.candidate.eq(reference_name)].set_index("day")
        for row in daily.itertuples():
            reference_score = reference.loc[row.day, "balanced_accuracy"]
            comparisons.append({"candidate": row.candidate, "reference": reference_name, "cohort": row.cohort,
                                "day": row.day, "reference_balanced_accuracy": reference_score,
                                "candidate_balanced_accuracy": row.balanced_accuracy,
                                "difference": row.balanced_accuracy - reference_score})
    pd.DataFrame(comparisons).to_csv(DESTINATION / "paired_day_comparison.csv", index=False)
    predictions.to_csv(DESTINATION / "predictions.csv.gz", index=False)
    support = predictions[predictions.candidate.eq(CONTROL)].copy()
    local = support.timestamp_utc.dt.tz_convert(LOCAL_ZONE)
    support["local_weekday"] = local.dt.day_name()
    support["local_hour"] = local.dt.hour
    support.groupby(["cohort", "local_weekday", "local_hour", "door_label"]).size().reset_index(name="labelled_rows").to_csv(DESTINATION / "clock_label_support.csv", index=False)
    return states, daily, action_summary, equal_day


def main():
    parser = argparse.ArgumentParser(description="Bounded time-context comparison with two frozen door references and a time-only control.")
    parser.add_argument("--check-only", action="store_true", help="Check clock/history and frozen inputs without fitting or writing results.")
    arguments = parser.parse_args()
    if not arguments.check_only and DESTINATION.exists():
        raise FileExistsError(f"Existing results are preserved: {DESTINATION}")
    check_time_context()
    check_history()
    known, candidates, intervals, events, parent_predictions, parent_protocol, before_hashes, raw_count, lag_error = load_frozen_inputs()
    print(f"Input checks passed: {len(known)} unchanged labelled rows; features { {name: len(columns) for name, columns in candidates.items()} }", flush=True)
    if arguments.check_only:
        assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
        return
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
        "purpose": "Two existing sensor references without/with identical local clock features, plus time-only control",
        "candidates": candidates, "feature_counts": {name: len(columns) for name, columns in candidates.items()},
        "classifier": parent_protocol["classifier"], "history": parent_protocol["history"],
        "clock_definition": "Asia/Nicosia local fractional time of day encoded as sine/cosine, plus fixed seven weekday indicators. Nine deterministic timestamp-only features; no absolute date, UTC offset, action/visit times or learned background. No sensor-clock interactions or Fourier-order tuning.",
        "clock_columns": CLOCK_COLUMNS, "timezone": str(LOCAL_ZONE),
        "outer_folds": parent_protocol["outer_folds"], "development_days": parent_protocol["development_days"],
        "benchmark_days": parent_protocol["benchmark_days"], "known_rows": len(known), "raw_unique_readings": raw_count,
        "selection": "Same training-only mean-fold all-known balanced accuracy, ties fewer features then name. Nested inner three-fold day selection among four sensor candidates only. Time-only is a diagnostic control, not eligible for sensor-model selection. Final choice written before benchmark predictions.",
        "fairness": "Exactly the same 7148 known timestamps/labels, fifteen-minute past-only history and day folds for all candidates, including time-only. Both no-time references must reproduce parent predictions and scores. Imputation/scaling/coefficients fitted on training days only.",
        "limitation": "All eighteen dates repeatedly inspected: exploratory grouped-day comparison, not fresh independent, chronological or cross-room validation. Weekday/clock may capture experiment or building schedules rather than a physical door signature. A weak simple time-only control does not rule out schedule dependence in sensor models.",
        "scope_limit": "No expected-background/seasonal residual model, occupancy retraining, physical experiment, sensor combination search, algorithm/threshold/smoothing tuning or dashboard deployment. Additive time context is not a learned environmental baseline.",
        "lag_max_target_error_seconds": lag_error, "source_hashes": before_hashes,
        "script_sha256": checksum(Path(__file__)),
    }
    DESTINATION.mkdir()
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    predictions, selection, ranking = evaluate(known, candidates, protocol)
    assert not predictions.duplicated(["candidate", "timestamp_utc"]).any()
    assert predictions.groupby("candidate").size().eq(len(known)).all()
    for name in REFERENCES:
        matched = predictions[predictions.candidate.eq(name)].merge(
            parent_predictions[parent_predictions.candidate.eq(name)], on="timestamp_utc", suffixes=("", "_parent"), validate="one_to_one")
        assert len(matched) == len(known)
        for column in ["prediction", "cohort", "fold", "door_label"]:
            assert matched[column].equals(matched[f"{column}_parent"]), (name, column)
        np.testing.assert_allclose(matched.score, matched.score_parent, rtol=0, atol=1e-10)
    states, daily, actions, equal_day = write_results(predictions, intervals, events)
    primary = states[states.scope.eq("all_known")]
    columns = ["candidate", "accuracy", "balanced_accuracy", "closed_recall", "open_recall",
               "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Door time context</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                "<h1>Local clock context versus sensor evidence: board 0036 door state</h1>",
                "<p>Fixed balanced logistic regression and original day exclusions. Nine identical clock features added to each reference: cyclic local hour and seven weekdays. Time-only control uses no sensor values but is scored on the same eligible timestamps. No seasonal background adjustment, new labels or deployment. Values in tables are fractions, not percentages; scores are not calibrated probabilities.</p>",
                f"<p>Sensor candidate selected using development CV before old benchmark predictions: <b>{html.escape(selection['final_training_only_choice'])}</b>. Time-only is a diagnostic control, not an eligible sensor-model selection.</p>",
                "<h2>Fourteen development dates: all known states</h2><div class='scroll'>",
                primary[primary.cohort.str.startswith("development")][columns].round(4).to_html(index=False), "</div>",
                "<h2>Four old benchmark dates, already inspected</h2><div class='scroll'>",
                primary[primary.cohort.str.startswith("original")][columns].round(4).to_html(index=False), "</div>",
                "<h2>Pre-benchmark development ranking</h2>", ranking.round(4).to_html(index=False),
                "<h2>Equal-day scores</h2><p>Only dates with both known states have defined daily balanced accuracy; all dates remain in the pooled tables.</p>", equal_day.round(4).to_html(index=False),
                "<h2>Action timing</h2><p>Three readings confirm, limited by interval end or fifteen minutes. Already predicting the desired state before the action is not successful detection. Wrong-state runs are per hour of corresponding labelled truth, not validated real-world alarms.</p><div class='scroll'>",
                actions.to_html(index=False), "</div><h2>Per-day results</h2><div class='scroll'>", daily.round(4).to_html(index=False),
                "</div><p>Improved time-aware scores do not prove physical sensing; comparable time-only scores suggest schedule dependence. Poor time-only performance does not prove that sensor models avoid schedule shortcuts. All dates already influenced hypotheses. Review day-level scores, both-state errors and delay before changing references.</p></body></html>"]
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "parent_references_reproduced": True, "clock_and_history_checks_passed": True,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(primary[primary.cohort.str.startswith("development")][columns].round(4).to_string(index=False), flush=True)
    print("Final training-only sensor choice:", selection["final_training_only_choice"], flush=True)


if __name__ == "__main__":
    main()
