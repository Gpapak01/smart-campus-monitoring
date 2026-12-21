import html
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_occupancy_revisions import add_change_features
from diagnose_door_model import attach_context, pure_actions, summarize
from plot_experiment_events import load_inputs
from prepare_experiment_labels import LOCAL_ZONE, ROOT, checksum
from train_experiment_models import METRICS, fit_pipeline, make_features


DESTINATION = ROOT / "models/door_sensor_selection_v1"


def build_long_history(readings):
    frame = readings.copy()
    frame["day"] = frame.timestamp_utc.dt.strftime("%Y-%m-%d")
    invalid = frame[METRICS].isna().any(axis=1)
    invalid |= ~frame.BME_T.between(-40, 85) | ~frame.SEN_T.between(-40, 85)
    invalid |= ~frame.BME_H.between(0, 100) | ~frame.SEN_H.between(0, 100)
    invalid |= frame[["PM2.5", "PM10"]].lt(0).any(axis=1)
    sen_columns = ["PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx", "SEN_T", "SEN_H"]
    invalid |= frame[sen_columns].eq(0).all(axis=1)
    breaks = frame.timestamp_utc.diff().dt.total_seconds().gt(45) | frame.day.ne(frame.day.shift())
    breaks |= invalid | invalid.shift(fill_value=True)
    pieces = []
    metric_columns = {}
    maximum_lag_error_seconds = 0.0
    for _, segment in frame[~invalid].groupby(breaks.cumsum()[~invalid]):
        values = segment.set_index("timestamp_utc")[METRICS]
        times = values.index
        ready = (times - times[0]).total_seconds() >= 900
        if not ready.any():
            continue
        feature_values = {}
        means = {minutes: values.rolling(f"{minutes}min", min_periods=2).mean() for minutes in [1, 5, 10, 15]}
        deviations = {minutes: values.rolling(f"{minutes}min", min_periods=2).std() for minutes in [5, 15]}
        lags = {}
        for minutes in [5, 10, 15]:
            targets = times - pd.Timedelta(minutes=minutes)
            positions = times.searchsorted(targets, side="right") - 1
            safe_positions = np.maximum(positions, 0)
            errors = (targets - times[safe_positions]).total_seconds().to_numpy()
            valid = (positions >= 0) & (errors >= 0) & (errors <= 45)
            lagged = values.iloc[safe_positions].copy()
            lagged.index = times
            lagged.loc[~valid, :] = np.nan
            assert (times[safe_positions][valid] <= targets[valid]).all()
            maximum_lag_error_seconds = max(maximum_lag_error_seconds, float(errors[valid].max()) if valid.any() else 0)
            lags[minutes] = lagged
        for metric in METRICS:
            series = {"current": values[metric]}
            series.update({f"mean_{minutes}min": means[minutes][metric] for minutes in means})
            series.update({f"std_{minutes}min": deviations[minutes][metric] for minutes in deviations})
            series.update({f"delta_{minutes}min": values[metric] - lags[minutes][metric] for minutes in lags})
            series["recent_5min_rate"] = (values[metric] - lags[5][metric]) / 5
            series["preceding_5min_rate"] = (lags[5][metric] - lags[10][metric]) / 5
            series["rate_change"] = series["recent_5min_rate"] - series["preceding_5min_rate"]
            metric_columns[metric] = []
            for name, value in series.items():
                column = f"long__{metric}__{name}"
                feature_values[column] = value
                metric_columns[metric].append(column)
        features = pd.DataFrame(feature_values, index=times)
        pieces.append(features.loc[ready])
    output = pd.concat(pieces).sort_index()
    assert output.index.is_unique
    return output, metric_columns, maximum_lag_error_seconds


def specifications(original_sets, long_columns):
    candidates = {
        "baseline_history_5min": {"columns": original_sets["history"], "metrics": METRICS, "family": "baseline"},
        "baseline_combined_5min": {"columns": original_sets["combined"], "metrics": METRICS, "family": "baseline"},
    }
    groups = {"long_all": METRICS}
    groups.update({f"long_without_{metric}": [other for other in METRICS if other != metric] for metric in METRICS})
    groups.update({
        "long_VOC_only": ["VOC"],
        "long_gases_only": ["VOC", "NOx"],
        "long_thermal_only": ["BME_T", "BME_H", "SEN_T", "SEN_H"],
        "long_particles_only": ["PM2.5", "PM10"],
    })
    for name, metrics in groups.items():
        candidates[name] = {"columns": [column for metric in metrics for column in long_columns[metric]],
                            "metrics": metrics, "family": "long_history"}
    return candidates


def train_predict(training, validation, columns):
    assert set(training.day).isdisjoint(validation.day)
    assert training.door_label.nunique() == 2
    pipeline = fit_pipeline("logistic_regression", training[columns], training.door_label.astype(int))
    output = validation[["timestamp_utc", "day", "SEQ", "door_label", "occupancy_count"]].copy()
    output["prediction"] = pipeline.predict(validation[columns])
    output["score"] = pipeline.predict_proba(validation[columns])[:, 1]
    return pipeline, output


def choose(scores, candidates):
    eligible = scores[scores.candidate.map(lambda name: candidates[name]["family"] == "long_history")]
    means = eligible.groupby("candidate").balanced_accuracy.mean().reset_index(name="selection_score")
    means["feature_count"] = means.candidate.map(lambda name: len(candidates[name]["columns"]))
    ranked = means.sort_values(["selection_score", "feature_count", "candidate"], ascending=[False, True, True])
    return ranked.iloc[0].candidate, ranked


def action_results(rows, actions):
    output = []
    for action in actions:
        if action["day"] not in set(rows.day):
            continue
        anchor = pd.Timestamp(action["anchor_utc"])
        start = max(anchor - pd.Timedelta(minutes=1), pd.Timestamp(action["previous_start_utc"]))
        end = min(anchor + pd.Timedelta(minutes=15), pd.Timestamp(action["end_utc"]))
        before = rows[(rows.timestamp_utc >= start) & (rows.timestamp_utc < anchor)]
        after = rows[(rows.timestamp_utc >= anchor) & (rows.timestamp_utc < end)]
        desired = int(action["new_state"] == "open")
        delay = np.nan
        if before.empty or after.empty:
            status = "insufficient_predictions"
        elif before.prediction.iloc[-1] == desired:
            status = "already_new_before_action_not_detection"
        else:
            status = "not_confirmed_within_available_15min"
            for offset in range(len(after) - 2):
                run = after.iloc[offset:offset + 3]
                if run.prediction.eq(desired).all() and run.timestamp_utc.diff().dt.total_seconds().dropna().le(45).all():
                    status = "confirmed_3_readings"
                    delay = (run.timestamp_utc.iloc[-1] - anchor).total_seconds()
                    break
        output.append({**action, "status": status, "confirmation_seconds": delay,
                       "available_minutes": (end - anchor).total_seconds() / 60,
                       **{f"confirmed_{minutes}min": bool(delay <= minutes * 60) if pd.notna(delay) else False for minutes in [2, 5, 10, 15]}})
    return output


def main():
    if DESTINATION.exists():
        raise FileExistsError("Existing comparison is preserved; do not overwrite or silently rerun.")
    original_directory = ROOT / "models/door_feature_comparison_v1"
    frozen_protocol = json.loads((original_directory / "protocol.json").read_text())
    source_paths = [ROOT / source["csv"] for source in frozen_protocol["reading_sources"]]
    source_paths += [ROOT / "data/events/prepared_v1" / name for name in ["manifest.json", "event_audit.csv", "intervals.csv"]]
    source_paths += list(original_directory.glob("*"))
    before_hashes = {str(path.relative_to(ROOT)): checksum(path) for path in source_paths if path.is_file()}
    frame, original_features, intervals, events, label_manifest, _ = make_features(ROOT / "data/events/prepared_v1")
    frame = attach_context(frame, intervals)
    frame, original_sets = add_change_features(frame, original_features["current_and_history"])
    _, readings, _, _ = load_inputs(ROOT / "data/events/prepared_v1")
    long_history, long_columns, lag_error = build_long_history(readings)
    frame = frame.merge(long_history.reset_index(), on="timestamp_utc", how="inner", validate="one_to_one")
    candidates = specifications(original_sets, long_columns)
    columns = sorted({column for spec in candidates.values() for column in spec["columns"]})
    original_count = int(frame.door_label.notna().sum())
    frame = frame[frame[columns].notna().all(axis=1)].copy()
    frame[columns] = frame[columns].astype(float)
    assert np.isfinite(frame[columns].to_numpy(dtype=float)).all()
    known = frame[frame.door_label.notna()].copy()
    assert set(known.day) == set(frozen_protocol["development_days"] + frozen_protocol["benchmark_days"])
    DESTINATION.mkdir()
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Bounded exploratory sensor ablation and longer past-history comparison, door state only, board0036",
        "classifier": "Same balanced LogisticRegression C=1, max_iter1500, seed42; median imputer and StandardScaler fitted only on training rows; threshold0.5",
        "candidate_count": len(candidates), "candidates": candidates,
        "history": "Past/current only, fifteen minutes continuous history, reset at UTC day/gap>45sec/invalid packet. Point lags use latest sample at or before target; target error <=45sec.",
        "lag_max_target_error_seconds": lag_error,
        "candidate_design": "Two previous short-history baselines; all long-history measurements; eight leave-one-measurement-out trials; four physical blocks. No experiment or measurement excluded because its response contradicted a hypothesis.",
        "selection": "Inner grouped-day CV selects among thirteen long-history candidates only; never use outer excluded or four original benchmark days for feature selection. Tie break: fewer features, then name.",
        "comparison_rows": "All candidates trained/scored on common eligible rows; baselines refitted, not direct comparison to old scores with different rows. Labels unchanged; no known action time, elapsed state duration, sequence, ID or calendar inputs.",
        "outer_folds": frozen_protocol["validation_folds"], "development_days": frozen_protocol["development_days"],
        "benchmark_days": frozen_protocol["benchmark_days"],
        "limitation": "ALL dates previously inspected and motivated candidate design. Nested folds prevent direct selection leakage but do not undo post-hoc hypothesis selection. Exploratory grouped-day, not prospective, chronological or cross-room validation. Not an occupancy model. No dashboard deployment.",
        "label_manifest_sha256": checksum(ROOT / "data/events/prepared_v1/manifest.json"),
        "source_hashes": before_hashes, "script_sha256": checksum(Path(__file__)),
        "dependency_hashes": {name: checksum(ROOT / name) for name in ["train_experiment_models.py", "compare_occupancy_revisions.py", "diagnose_door_model.py", "plot_experiment_events.py", "prepare_experiment_labels.py"]},
        "all_eligible_known_rows": len(known), "rows_after_history_merge_before_nonfinite_filter": original_count,
    }
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    selection_rows, nested_audit, prediction_pieces = [], [], []
    with threadpool_limits(limits=2):
        for fold_number, excluded_days in enumerate(frozen_protocol["validation_folds"]):
            training_days = sorted(set(frozen_protocol["development_days"]) - set(excluded_days))
            training = known[known.day.isin(training_days)]
            validation = known[known.day.isin(excluded_days)].copy()
            assert set(training.day).isdisjoint(excluded_days)
            inner_rows = []
            for inner_fold in range(3):
                inner_days = training_days[inner_fold::3]
                inner_training = training[~training.day.isin(inner_days)]
                inner_validation = training[training.day.isin(inner_days)]
                assert set(inner_training.day).isdisjoint(inner_validation.day)
                assert not set(excluded_days) & (set(inner_training.day) | set(inner_validation.day))
                for name, spec in candidates.items():
                    if spec["family"] != "long_history":
                        continue
                    _, predictions = train_predict(inner_training, inner_validation, spec["columns"])
                    inner_rows.append({"outer_fold": fold_number, "inner_fold": inner_fold, "candidate": name, **summarize(predictions)})
                nested_audit.append({"outer_fold": fold_number, "inner_fold": inner_fold,
                                     "outer_excluded": excluded_days, "training_days": sorted(inner_training.day.unique()),
                                     "validation_days": sorted(inner_validation.day.unique())})
            selected_name, ranked = choose(pd.DataFrame(inner_rows), candidates)
            pd.DataFrame(inner_rows).to_csv(DESTINATION / f"inner_scores_fold{fold_number}.csv", index=False)
            ranked.to_csv(DESTINATION / f"inner_ranking_fold{fold_number}.csv", index=False)
            selection_rows.append({"outer_fold": fold_number, "excluded_days": excluded_days, "selected_candidate": selected_name})
            for name, spec in candidates.items():
                _, predictions = train_predict(training, validation, spec["columns"])
                predictions["candidate"] = name
                predictions["selected_source"] = name
                predictions["cohort"] = "development_outer_CV_already_inspected"
                predictions["fold"] = fold_number
                prediction_pieces.append(predictions)
                if name == selected_name:
                    selected_predictions = predictions.copy()
                    selected_predictions["candidate"] = "nested_selected_long_history"
                    prediction_pieces.append(selected_predictions)
            print(f"Outer fold {fold_number}: training-only selection={selected_name}", flush=True)
        fixed_predictions = pd.concat(prediction_pieces, ignore_index=True)
        selection_scores = []
        for (name, fold_number), subset in fixed_predictions[fixed_predictions.candidate.ne("nested_selected_long_history")].groupby(["candidate", "fold"]):
            selection_scores.append({"candidate": name, "fold": fold_number, **summarize(subset)})
        final_name, final_ranking = choose(pd.DataFrame(selection_scores), candidates)
        selection = {"nested_outer_choices": selection_rows, "final_training_only_choice": final_name,
                     "chosen_before_benchmark_predictions": True, "not_a_new_unseen_benchmark": True}
        (DESTINATION / "selection_before_benchmark.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        final_ranking.to_csv(DESTINATION / "final_development_ranking.csv", index=False)
        training = known[known.day.isin(frozen_protocol["development_days"])]
        benchmark = known[known.day.isin(frozen_protocol["benchmark_days"])]
        for name, spec in candidates.items():
            pipeline, predictions = train_predict(training, benchmark, spec["columns"])
            predictions["candidate"] = name
            predictions["selected_source"] = name
            predictions["cohort"] = "original_four_benchmark_days_already_inspected"
            predictions["fold"] = -1
            prediction_pieces.append(predictions)
            if name == final_name:
                selected_predictions = predictions.copy()
                selected_predictions["candidate"] = "nested_selected_long_history"
                prediction_pieces.append(selected_predictions)
                joblib.dump({"pipeline": pipeline, "feature_columns": spec["columns"], "selected_candidate": name,
                             "purpose": "exploratory research only; not deployed", "protocol": protocol}, DESTINATION / "exploratory_selected_model.joblib")
    predictions = pd.concat(prediction_pieces, ignore_index=True)
    assert not predictions.duplicated(["candidate", "timestamp_utc"]).any()
    state_rows, day_rows, action_rows = [], [], []
    actions = pure_actions(intervals, events)
    for (name, cohort), subset in predictions.groupby(["candidate", "cohort"]):
        for scope, rows in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
            state_rows.append({"candidate": name, "cohort": cohort, "scope": scope, **summarize(rows)})
        for day, rows in subset.groupby("day"):
            day_rows.append({"candidate": name, "cohort": cohort, "day": day, **summarize(rows)})
        action_rows.extend({"candidate": name, "cohort": cohort, **row} for row in action_results(subset, actions))
    states = pd.DataFrame(state_rows)
    daily = pd.DataFrame(day_rows)
    actions_table = pd.DataFrame(action_rows)
    states.to_csv(DESTINATION / "state_metrics.csv", index=False)
    daily.to_csv(DESTINATION / "per_day_metrics.csv", index=False)
    actions_table.to_csv(DESTINATION / "action_details.csv", index=False)
    action_summary = actions_table.groupby(["candidate", "cohort"]).agg(
        actions=("event_id", "size"), within_2min=("confirmed_2min", "sum"), within_5min=("confirmed_5min", "sum"),
        within_10min=("confirmed_10min", "sum"), within_15min=("confirmed_15min", "sum"),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum()),
    ).reset_index()
    action_summary.to_csv(DESTINATION / "action_summary.csv", index=False)
    pd.DataFrame(nested_audit).to_json(DESTINATION / "nested_fold_audit.json", orient="records", indent=2)
    selected_columns = ["timestamp_utc", "day", "SEQ", "door_label", "occupancy_count", "prediction", "score", "candidate", "selected_source", "cohort", "fold"]
    predictions[selected_columns].to_csv(DESTINATION / "predictions.csv.gz", index=False)
    comparisons = []
    baseline = daily[daily.candidate.eq("baseline_combined_5min")].set_index("day")
    selected = daily[daily.candidate.eq("nested_selected_long_history")].set_index("day")
    for day in sorted(baseline.index):
        comparisons.append({"day": day, "cohort": baseline.loc[day, "cohort"],
                            "baseline_balanced_accuracy": baseline.loc[day, "balanced_accuracy"],
                            "selected_balanced_accuracy": selected.loc[day, "balanced_accuracy"],
                            "difference": selected.loc[day, "balanced_accuracy"] - baseline.loc[day, "balanced_accuracy"]})
    paired = pd.DataFrame(comparisons)
    paired.to_csv(DESTINATION / "paired_day_comparison.csv", index=False)
    display = states[states.scope.eq("occupied_known")][["candidate", "cohort", "accuracy", "balanced_accuracy", "closed_recall", "open_recall", "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]]
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>Door sensor selection</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}</style></head><body>",
                "<h1>Door classification: sensor selection and longer history</h1>",
                "<p>Same balanced logistic regression and original labels; systematic input changes only. Neither hardware nor dashboard model was changed. Predictions use only current/past readings; action anchors are used only for evaluation. All dates already inspected: exploratory results, not prospective validation.</p>",
                "<p>All candidates use the same common eligible rows and full original training-label policy. Two refitted short-history controls separate sensor selection from longer-history changes. Thirteen fixed long-history candidates include every single-measurement omission and four blocks, not just favorable VOC examples. Fifteen minutes of startup history is not automatically fifteen minutes of detection delay.</p>",
                f"<p>Final choice selected from development days before calculating benchmark predictions: <b>{html.escape(final_name)}</b>. Nested training-only choices: {html.escape(str(selection_rows))}.</p>",
                "<p>Source-label occupancy is NOT an input. Occupied-only tables are an evaluation breakdown. No candidate is a validated occupancy detector. An open score is not a calibrated probability. Benchmark dates are old inspected dates, not a new final test. False-run counts use three consecutive wrong readings and are per hour of the corresponding known true state, not independent alarms.</p>",
                "<h2>Occupied-room state metrics (fractions, not percentages)</h2><div class='scroll'>", display.round(4).to_html(index=False), "</div>",
                "<h2>Training-side ranking</h2>", final_ranking.round(4).to_html(index=False),
                "<h2>Per-day comparison with refitted combined baseline</h2>", paired.round(4).to_html(index=False),
                "<h2>Pure actions</h2><p>Three readings confirm a change; already predicting the desired state before the action is not counted as detection. Evaluation ends at fifteen minutes or the next interval end. Unknown intervals are not automatically quiet negatives.</p>",
                "<div class='scroll'>", action_summary.to_html(index=False), "</div></body></html>"]
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    assert before_hashes == {name: checksum(ROOT / name) for name in before_hashes}
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(display[display.candidate.isin(["baseline_history_5min", "baseline_combined_5min", "long_all", "nested_selected_long_history"])].round(4).to_string(index=False), flush=True)
    print("Final training-only choice:", final_name, flush=True)


if __name__ == "__main__":
    main()
