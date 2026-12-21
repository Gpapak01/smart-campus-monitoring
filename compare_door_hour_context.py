import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_door_sensor_selection import action_results, train_predict
from compare_door_time_context import REFERENCES, add_time_context, check_time_context, load_frozen_inputs
from diagnose_door_model import pure_actions, summarize
from prepare_experiment_labels import LOCAL_ZONE, ROOT, checksum


DESTINATION = ROOT / "models/door_hour_context_v1"
HOUR_COLUMNS = ["clock_sin", "clock_cos"]
SENSOR_CANDIDATES = [*REFERENCES, *[f"{name}_with_hour" for name in REFERENCES]]
CONTROL = "hour_only"
SELECTED = "nested_selected_sensor_candidate"


def check_hour_only():
    check_time_context()
    frame = pd.DataFrame({"timestamp_utc": pd.to_datetime([
        "2026-11-02T10:00:00Z", "2026-11-03T10:00:00Z", "2026-11-07T10:00:00Z",
    ], utc=True)})
    output = add_time_context(frame)
    assert output.weekday_Monday.iloc[0] == output.weekday_Tuesday.iloc[1] == output.weekday_Saturday.iloc[2] == 1
    np.testing.assert_array_equal(output[HOUR_COLUMNS].to_numpy(), np.repeat(output[HOUR_COLUMNS].iloc[:1].to_numpy(), 3, axis=0))
    print("Hour-only check passed: same local time has identical inputs across different weekdays.", flush=True)


def load_inputs():
    known, prior_candidates, intervals, events, parent_predictions, protocol, before_hashes, raw_count, lag_error = load_frozen_inputs()
    prior = ROOT / "models/door_time_context_v1"
    prior_manifest = json.loads((prior / "manifest.json").read_text())
    prior_protocol = json.loads((prior / "protocol.json").read_text())
    for name, digest in prior_manifest["outputs"].items():
        assert checksum(prior / name) == digest, name
    for name, digest in prior_protocol["source_hashes"].items():
        assert checksum(ROOT / name) == digest, name
    assert checksum(ROOT / "compare_door_time_context.py") == prior_protocol["script_sha256"]
    for path in [*prior.iterdir(), ROOT / "compare_door_time_context.py"]:
        if path.is_file():
            before_hashes[str(path.relative_to(ROOT))] = checksum(path)
    candidates = {name: prior_candidates[name] for name in REFERENCES}
    candidates.update({f"{name}_with_hour": prior_candidates[name] + HOUR_COLUMNS for name in REFERENCES})
    candidates[CONTROL] = HOUR_COLUMNS
    assert list(candidates) == [*SENSOR_CANDIDATES, CONTROL]
    assert len(known) == 7148
    for name, columns in candidates.items():
        assert not any(column.startswith("weekday_") for column in columns)
        assert np.isfinite(known[columns].to_numpy(dtype=float)).all()
        if name.endswith("_with_hour"):
            assert columns[:-2] == candidates[name.removesuffix("_with_hour")]
    assert candidates[CONTROL] == HOUR_COLUMNS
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
                     "hour_only_excluded_from_sensor_selection": True}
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
    paired = []
    for reference_name in [*REFERENCES, CONTROL]:
        reference = daily[daily.candidate.eq(reference_name)].set_index("day")
        for row in daily.itertuples():
            reference_score = reference.loc[row.day, "balanced_accuracy"]
            paired.append({"candidate": row.candidate, "reference": reference_name, "cohort": row.cohort,
                           "day": row.day, "reference_balanced_accuracy": reference_score,
                           "candidate_balanced_accuracy": row.balanced_accuracy,
                           "difference": row.balanced_accuracy - reference_score})
    pd.DataFrame(paired).to_csv(DESTINATION / "paired_day_comparison.csv", index=False)
    predictions.to_csv(DESTINATION / "predictions.csv.gz", index=False)
    previous = pd.read_csv(ROOT / "models/door_time_context_v1/state_metrics.csv")
    comparison = []
    for context, table in [("none_or_hour_only", states), ("hour_and_weekday_previous_run", previous)]:
        for row in table[table.scope.eq("all_known") & table.candidate.ne(SELECTED)].to_dict("records"):
            if context.startswith("hour_and_weekday") and row["candidate"] in REFERENCES:
                continue
            comparison.append({"context_run": context, **row})
    ablation = pd.DataFrame(comparison)
    ablation.to_csv(DESTINATION / "time_ablation_comparison.csv", index=False)
    return states, daily, action_summary, equal_day, ablation


def main():
    parser = argparse.ArgumentParser(description="Hour-only door comparison without weekday and without changing existing artifacts.")
    parser.add_argument("--check-only", action="store_true", help="Validate hour features and frozen inputs without fitting or writing results.")
    arguments = parser.parse_args()
    if not arguments.check_only and DESTINATION.exists():
        raise FileExistsError(f"Existing results are preserved: {DESTINATION}")
    check_hour_only()
    known, candidates, intervals, events, parent_predictions, parent_protocol, before_hashes, raw_count, lag_error = load_inputs()
    print(f"Input checks passed: {len(known)} unchanged labelled rows; features { {name: len(columns) for name, columns in candidates.items()} }", flush=True)
    if arguments.check_only:
        assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
        return
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
        "purpose": "Two no-time sensor references with/without cyclic local time of day, plus hour-only control; weekday deliberately excluded",
        "candidates": candidates, "feature_counts": {name: len(columns) for name, columns in candidates.items()},
        "classifier": parent_protocol["classifier"], "history": parent_protocol["history"],
        "hour_definition": "The exact same sine/cosine of local fractional time of day as the previous time-context run; remove all seven weekday indicators. No new harmonics, bins or sensor-time interactions. No date, UTC offset or action/visit times. This is additive classifier context, NOT expected environmental background/residual adjustment.",
        "hour_columns": HOUR_COLUMNS, "timezone": str(LOCAL_ZONE),
        "outer_folds": parent_protocol["outer_folds"], "development_days": parent_protocol["development_days"],
        "benchmark_days": parent_protocol["benchmark_days"], "known_rows": len(known), "raw_unique_readings": raw_count,
        "selection": "Unchanged mean-fold all-known balanced accuracy; ties fewer features then name. Nested inner three-fold day selection among four sensor candidates. Hour-only is an excluded diagnostic control. Final choice written before old benchmark predictions.",
        "fairness": "Same7148known timestamps/labels, causal history and day folds for all candidates. Both no-hour references must reproduce parent predictions and scores. Imputation/scaling/coefficients fitted on training days only. No weekday column is passed to any estimator.",
        "limitation": "All eighteen dates repeatedly inspected; exploratory grouped-day comparison, NOT new independent, chronological or cross-room validation. Removing weekday is a post-hoc hypothesis. Weak hour-only control does not rule out temporal confounding through sensor readings.",
        "scope_limit": "No occupancy training/relabeling, new ensemble, background/seasonal residual model, threshold/smoothing tuning, further particle combinations, physical experiment, firmware or dashboard change.",
        "lag_max_target_error_seconds": lag_error, "source_hashes": before_hashes, "script_sha256": checksum(Path(__file__)),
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
    states, daily, actions, equal_day, ablation = write_results(predictions, intervals, events)
    primary = states[states.scope.eq("all_known")]
    columns = ["candidate", "accuracy", "balanced_accuracy", "closed_recall", "open_recall",
               "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Door hour-only context</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                "<h1>Hour of day without weekday: board0036 door state</h1>",
                "<p>Fixed balanced logistic regression and original excluded-day folds. Exactly two cyclic local-hour features; no weekday. Same eligible rows for the hour-only control. No ensemble, expected-background model, occupancy retraining or deployment. Table values are fractions, not percentages; model scores are not calibrated confidence.</p>",
                f"<p>Development-only sensor choice before old benchmark predictions: <b>{html.escape(selection['final_training_only_choice'])}</b>. All dates already inspected, not new independent evidence.</p>",
                "<h2>Fourteen development dates: all known states</h2><div class='scroll'>",
                primary[primary.cohort.str.startswith("development")][columns].round(4).to_html(index=False), "</div>",
                "<h2>Four old benchmark dates, already inspected</h2><div class='scroll'>",
                primary[primary.cohort.str.startswith("original")][columns].round(4).to_html(index=False), "</div>",
                "<h2>Training-side ranking</h2>", ranking.round(4).to_html(index=False),
                "<h2>Equal-day scores</h2><p>Only dates with both known states have defined daily balanced accuracy; all dates remain in the pooled tables.</p>", equal_day.round(4).to_html(index=False),
                "<h2>Action timing</h2><p>Three readings confirm, limited by interval end or fifteen minutes. Already predicting the desired state before the action is not successful detection. Wrong-state runs use corresponding known true-state hours, not validated alarm deployment.</p><div class='scroll'>",
                actions.to_html(index=False), "</div><h2>Per-day results</h2><div class='scroll'>", daily.round(4).to_html(index=False),
                "</div><h2>Previous hour+weekday versus this hour-only ablation</h2><div class='scroll'>",
                ablation[["context_run", "candidate", "cohort", "accuracy", "balanced_accuracy"]].round(4).to_html(index=False),
                "</div><p>No background-adjusted readings or blended model were produced. Review these results and the separate error-overlap diagnostic before authorizing any next model.</p></body></html>"]
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "parent_references_reproduced": True, "hour_only_checks_passed": True,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(primary[primary.cohort.str.startswith("development")][columns].round(4).to_string(index=False), flush=True)
    print("Final training-only sensor choice:", selection["final_training_only_choice"], flush=True)


if __name__ == "__main__":
    main()
