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


DESTINATION = ROOT / "models/door_gas_additions_v1"
GAS_GROUPS = {
    "gas_only": ["VOC", "NOx"],
    "gas_plus_temperature": ["VOC", "NOx", "BME_T", "SEN_T"],
    "gas_plus_humidity": ["VOC", "NOx", "BME_H", "SEN_H"],
    "gas_plus_particles": ["VOC", "NOx", "PM2.5", "PM10"],
}


def select_candidate(scores, candidates):
    eligible = scores[scores.candidate.isin(GAS_GROUPS)]
    ranking = eligible.groupby("candidate").balanced_accuracy.mean().reset_index(name="selection_score")
    ranking["feature_count"] = ranking.candidate.map(lambda name: len(candidates[name]))
    ranking = ranking.sort_values(["selection_score", "feature_count", "candidate"], ascending=[False, True, True])
    return ranking.iloc[0].candidate, ranking


def main():
    if DESTINATION.exists():
        raise FileExistsError("Existing comparison is preserved; use a separate version for a different protocol.")
    parent = ROOT / "models/door_sensor_selection_v1"
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    parent_protocol = json.loads((parent / "protocol.json").read_text())
    for name, digest in parent_manifest["outputs"].items():
        assert checksum(parent / name) == digest, name
    source_paths = [ROOT / name for name in parent_protocol["source_hashes"]]
    source_paths += [path for path in parent.iterdir() if path.is_file()]
    before_hashes = {str(path.relative_to(ROOT)): checksum(path) for path in source_paths}
    frame, original_features, intervals, events, _, _ = make_features(ROOT / "data/events/prepared_v1")
    frame = attach_context(frame, intervals)
    frame, original_sets = add_change_features(frame, original_features["current_and_history"])
    _, readings, _, _ = load_inputs(ROOT / "data/events/prepared_v1")
    history, long_columns, lag_error = build_long_history(readings)
    frame = frame.merge(history.reset_index(), on="timestamp_utc", how="inner", validate="one_to_one")
    candidates = {
        "baseline_history_5min": original_sets["history"],
        "baseline_combined_5min": original_sets["combined"],
        "all_measurements_long": [column for metric in METRICS for column in long_columns[metric]],
        **{name: [column for metric in metrics for column in long_columns[metric]] for name, metrics in GAS_GROUPS.items()},
    }
    all_columns = sorted({column for columns in candidates.values() for column in columns})
    frame = frame[frame[all_columns].notna().all(axis=1)].copy()
    frame[all_columns] = frame[all_columns].astype(float)
    assert np.isfinite(frame[all_columns].to_numpy(dtype=float)).all()
    known = frame[frame.door_label.notna()].copy()
    assert len(known) == parent_protocol["all_eligible_known_rows"]
    assert set(known.day) == set(parent_protocol["development_days"] + parent_protocol["benchmark_days"])
    DESTINATION.mkdir()
    dependencies = ["compare_door_sensor_selection.py", "compare_occupancy_revisions.py", "train_experiment_models.py",
                    "diagnose_door_model.py", "plot_experiment_events.py", "prepare_experiment_labels.py"]
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Fixed gas reference plus one supporting measurement group at a time; door-state classification on0036 only",
        "classifier": parent_protocol["classifier"], "history": parent_protocol["history"],
        "candidates": candidates, "gas_groups": GAS_GROUPS,
        "feature_counts": {name: len(columns) for name, columns in candidates.items()},
        "development_days": parent_protocol["development_days"], "benchmark_days": parent_protocol["benchmark_days"],
        "outer_folds": parent_protocol["outer_folds"],
        "selection": "Nested training-only grouped-day CV chooses among the four gas candidates, never controls. Inner3fold mean pooled all-known balanced accuracy; ties fewer features then name. Final selection from development CV recorded before old-benchmark predictions.",
        "fairness": "Same7148eligible labelled rows, unchanged labels/hyperparameters/history/threshold for all candidates. Both old short controls, gas-only and all-long controls must reproduce parent predictions and scores. No favorable-session filtering.",
        "scope_limit": "No time-of-day, weekday, learned background, new humidity formula, smoothing/threshold optimization, ensemble, new classifier, occupancy retraining, physical experiment or live deployment. No pairwise combinations of added groups.",
        "validation_limit": "All eighteen dates already inspected and used to motivate hypotheses. Exploratory grouped-day reuse, not prospective/chronological/cross-room evidence; nesting does not erase post-hoc hypothesis selection.",
        "primary_metrics": "All-known pooled state metrics; occupied-only is a labelled breakdown. Per-day two-state balanced accuracy excludes undefined single-state-day values; action timing and sustained error runs reported separately.",
        "lag_max_target_error_seconds": lag_error, "source_hashes": before_hashes,
        "script_sha256": checksum(Path(__file__)),
        "dependency_hashes": {name: checksum(ROOT / name) for name in dependencies},
        "known_rows": len(known), "raw_unique_readings": len(readings),
    }
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    prediction_pieces, selection_rows, fold_audit = [], [], []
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
                for name in GAS_GROUPS:
                    _, predictions = train_predict(inner_training, inner_validation, candidates[name])
                    inner_rows.append({"outer_fold": fold_number, "inner_fold": inner_fold, "candidate": name, **summarize(predictions)})
                fold_audit.append({"outer_fold": fold_number, "inner_fold": inner_fold, "excluded_days": excluded,
                                   "training_days": sorted(inner_training.day.unique()), "validation_days": sorted(inner_validation.day.unique())})
            selected_name, ranking = select_candidate(pd.DataFrame(inner_rows), candidates)
            pd.DataFrame(inner_rows).to_csv(DESTINATION / f"inner_scores_fold{fold_number}.csv", index=False)
            ranking.to_csv(DESTINATION / f"inner_ranking_fold{fold_number}.csv", index=False)
            selection_rows.append({"outer_fold": fold_number, "excluded_days": excluded, "selected_candidate": selected_name})
            for name, columns in candidates.items():
                _, predictions = train_predict(training, validation, columns)
                predictions["candidate"] = name
                predictions["selected_source"] = name
                predictions["fold"] = fold_number
                predictions["cohort"] = "development_outer_CV_already_inspected"
                prediction_pieces.append(predictions)
                if name == selected_name:
                    selected_predictions = predictions.copy()
                    selected_predictions["candidate"] = "nested_selected_gas_candidate"
                    prediction_pieces.append(selected_predictions)
            print(f"Outer fold{fold_number} training-only choice: {selected_name}", flush=True)
        outer_predictions = pd.concat(prediction_pieces, ignore_index=True)
        ranking_rows = []
        for (name, fold_number), subset in outer_predictions[outer_predictions.candidate.isin(GAS_GROUPS)].groupby(["candidate", "fold"]):
            ranking_rows.append({"candidate": name, "fold": fold_number, **summarize(subset)})
        final_name, final_ranking = select_candidate(pd.DataFrame(ranking_rows), candidates)
        final_ranking.to_csv(DESTINATION / "final_development_ranking.csv", index=False)
        selection = {"outer_choices": selection_rows, "final_training_only_choice": final_name,
                     "chosen_before_benchmark_predictions": True, "benchmark_already_inspected": True}
        (DESTINATION / "selection_before_benchmark.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        training = known[known.day.isin(protocol["development_days"])]
        benchmark = known[known.day.isin(protocol["benchmark_days"])]
        for name, columns in candidates.items():
            pipeline, predictions = train_predict(training, benchmark, columns)
            predictions["candidate"] = name
            predictions["selected_source"] = name
            predictions["fold"] = -1
            predictions["cohort"] = "original_four_benchmark_days_already_inspected"
            prediction_pieces.append(predictions)
            if name in GAS_GROUPS:
                joblib.dump({"pipeline": pipeline, "feature_columns": columns, "candidate": name,
                             "purpose": "Exploratory; not deployed", "protocol": protocol}, DESTINATION / f"exploratory_{name}.joblib")
            if name == final_name:
                selected_predictions = predictions.copy()
                selected_predictions["candidate"] = "nested_selected_gas_candidate"
                prediction_pieces.append(selected_predictions)
    predictions = pd.concat(prediction_pieces, ignore_index=True)
    assert not predictions.duplicated(["candidate", "timestamp_utc"]).any()
    assert predictions.groupby("candidate").size().nunique() == 1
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
    pd.DataFrame(fold_audit).to_json(DESTINATION / "nested_fold_audit.json", orient="records", indent=2)
    predictions.to_csv(DESTINATION / "predictions.csv.gz", index=False)
    parent_predictions = pd.read_csv(parent / "predictions.csv.gz")
    parent_predictions["timestamp_utc"] = pd.to_datetime(parent_predictions.timestamp_utc, format="mixed", utc=True)
    for current, previous in [("baseline_history_5min", "baseline_history_5min"), ("baseline_combined_5min", "baseline_combined_5min"),
                              ("all_measurements_long", "long_all"), ("gas_only", "long_gases_only")]:
        matched = predictions[predictions.candidate.eq(current)].merge(
            parent_predictions[parent_predictions.candidate.eq(previous)], on="timestamp_utc", suffixes=("", "_parent"), validate="one_to_one")
        assert len(matched) == len(known)
        assert matched.prediction.eq(matched.prediction_parent).all()
        np.testing.assert_allclose(matched.score, matched.score_parent, rtol=0, atol=1e-10)
    reference = daily[daily.candidate.eq("gas_only")].set_index("day")
    comparisons = []
    for name in [*GAS_GROUPS, "nested_selected_gas_candidate"]:
        candidate = daily[daily.candidate.eq(name)].set_index("day")
        for day, row in candidate.iterrows():
            comparisons.append({"candidate": name, "day": day, "cohort": row.cohort,
                                "gas_balanced_accuracy": reference.loc[day, "balanced_accuracy"],
                                "candidate_balanced_accuracy": row.balanced_accuracy,
                                "difference": row.balanced_accuracy - reference.loc[day, "balanced_accuracy"]})
    paired = pd.DataFrame(comparisons)
    paired.to_csv(DESTINATION / "paired_day_comparison.csv", index=False)
    development = states[(states.scope == "all_known") & states.cohort.str.startswith("development")]
    benchmark = states[(states.scope == "all_known") & states.cohort.str.startswith("original")]
    display_columns = ["candidate", "accuracy", "balanced_accuracy", "closed_recall", "open_recall",
                       "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Gas model additions</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                "<h1>Gas model: temperature, humidity or particles added separately</h1>",
                "<p>Fixed balanced logistic regression, fifteen-minute past-only representations, original labels and grouped-day folds. Three additional groups are tested separately, not silently combined. Controls reproduce previous predictions. All dates already inspected: exploratory, not prospective validation. No dashboard deployment.</p>",
                f"<p>Final group chosen on development CV before old benchmark predictions: <b>{html.escape(final_name)}</b>. Nested training-only choices: {html.escape(str(selection_rows))}.</p>",
                "<p>Tables below use all known-state rows. Accuracy/recall values are fractions. A nested selector is a selection procedure, not a single new physical sensor. Individual days with only one state cannot assess both recalls. Scores are not calibrated probabilities.</p>",
                "<h2>Fourteen development dates</h2><div class='scroll'>", development[display_columns].round(4).to_html(index=False), "</div>",
                "<h2>Four old, already inspected benchmark dates</h2><div class='scroll'>", benchmark[display_columns].round(4).to_html(index=False), "</div>",
                "<h2>Training-side ranking</h2>", final_ranking.round(4).to_html(index=False),
                "<h2>Per-day differences versus gas-only</h2><div class='scroll'>", paired.round(4).to_html(index=False), "</div>",
                "<h2>Pure-action responsiveness</h2><p>Already predicting the desired state before the action is not counted as detection. Three consecutive predictions confirm; evaluation ends at the next interval end or fifteen minutes. False-state runs above use at least three readings and are per hour of the corresponding known true state, not independent deployable alarms.</p><div class='scroll'>",
                action_summary.to_html(index=False), "</div><h2>Not tested here</h2><p>Direct clock/weekday inputs, time-only control, learned expected-background/residual features, combinations of additions, new algorithms, thresholds or smoothing, fresh experiments and live integration remain unimplemented in this comparison.</p></body></html>"]
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "parent_controls_reproduced": True, "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(development[display_columns].round(4).to_string(index=False), flush=True)
    print("Final training-only choice:", final_name, flush=True)


if __name__ == "__main__":
    main()
