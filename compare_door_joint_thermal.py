import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from compare_door_gas_additions import GAS_GROUPS
from compare_door_sensor_selection import action_results, build_long_history, train_predict
from compare_door_updated_blend import BLEND
from compare_occupancy_history import ensure_new_destination, verify_unchanged
from compare_occupancy_joint_thermal import verified_protocol
from compare_occupancy_revisions import add_change_features
from diagnose_door_full_overlap import PRIMARY
from diagnose_door_model import attach_context, pure_actions, summarize
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import METRICS


SOURCE = ROOT / "models/door_gas_additions_v1"
FINAL = ROOT / "models/door_updated_blend_v1"
PROTECTION_SOURCE = ROOT / "models/occupancy_classifier_families_v1"
FEATURE_SOURCE = ROOT / "models/classification_trial_v1"
DESTINATION = ROOT / "models/door_joint_thermal_v1"
TARGET = "gas_plus_temperature_humidity"
CONTROLS = [*GAS_GROUPS, "all_measurements_long"]
FINAL_CANDIDATES = [*PRIMARY.values(), BLEND]
METADATA = ["timestamp_utc", "day", "door_label", "occupancy_count", "cohort", "fold"]
LABELS = {
    "gas_only": "Original: gas",
    "gas_plus_temperature": "Original: gas + T",
    "gas_plus_humidity": "Original: gas + H",
    "gas_plus_particles": "Original: gas + PM2.5/PM10",
    "all_measurements_long": "Original: all 8 measurements",
    TARGET: "NEW: gas + T + H (no particles)",
    PRIMARY["A"]: "Retained A: logistic gas",
    PRIMARY["B"]: "Retained B: gas + PM1/PM2.5/PM10",
    PRIMARY["C"]: "Retained C: old A/B ensemble",
    PRIMARY["D"]: "Retained D: logistic gas + background",
    PRIMARY["E"]: "Retained E: boosting gas/particles/background",
    BLEND: "Retained: updated B/D ensemble",
}


def build_specifications(parent_candidates):
    specifications = {name: list(parent_candidates[name]) for name in CONTROLS}
    humidity = [column for column in specifications["gas_plus_humidity"] if column not in specifications["gas_only"]]
    specifications[TARGET] = [*specifications["gas_plus_temperature"], *humidity]
    expected_metrics = {"VOC", "NOx", "BME_T", "SEN_T", "BME_H", "SEN_H"}
    columns = specifications[TARGET]
    if len(columns) != 78 or len(set(columns)) != 78 or len(humidity) != 26:
        raise ValueError("Exactly 78 existing inputs: the52 gas+T inputs plus26 existing humidity inputs.")
    if any(not column.startswith("long__") or column.split("__")[1] not in expected_metrics for column in columns):
        raise ValueError("Only the existing six gas/temperature/humidity measurements are permitted.")
    if {metric: sum(column.split("__")[1] == metric for column in columns) for metric in expected_metrics} != {metric: 13 for metric in expected_metrics}:
        raise ValueError("All thirteen unchanged door-history features are required per measurement.")
    return specifications


def verified_directory(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["outputs"].items():
        if checksum(directory / name) != digest:
            raise ValueError(f"Archived output changed: {directory.name}/{name}")
    return json.loads((directory / "protocol.json").read_text(encoding="utf-8"))


def read_predictions(directory):
    frame = pd.read_csv(directory / "predictions.csv.gz", float_precision="round_trip")
    frame.timestamp_utc = pd.to_datetime(frame.timestamp_utc, format="mixed", utc=True)
    return frame


def validate_metadata(reference, current):
    if current.timestamp_utc.duplicated().any() or reference.timestamp_utc.duplicated().any():
        raise ValueError("Each stream must have one prediction per labelled timestamp.")
    first = current.sort_values("timestamp_utc").reset_index(drop=True)
    second = reference.sort_values("timestamp_utc").reset_index(drop=True)
    pd.testing.assert_frame_equal(first[METADATA], second[METADATA], check_dtype=False)


def fit_fixed(training, validation, columns):
    if set(training.day) & set(validation.day) or training.door_label.nunique() != 2 or validation.empty:
        raise ValueError("Two training states and disjoint, nonempty validation dates are required.")
    if not np.isfinite(training[columns]).all().all() or not np.isfinite(validation[columns]).all().all():
        raise ValueError("All candidates must use the unchanged finite-feature cohort.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline, predictions = train_predict(training, validation, columns)
    settings = pipeline.named_steps["model"].get_params()
    if any(settings[key] != value for key, value in {"C": 1.0, "class_weight": "balanced", "max_iter": 1500, "random_state": 42}.items()):
        raise ValueError("The original fixed logistic settings must not change.")
    np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, training[columns].mean(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pipeline.named_steps["imputer"].statistics_, training[columns].median(), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(predictions.prediction, predictions.score.gt(0.5).astype(int))
    return predictions


def load_frozen():
    protection = verified_protocol(PROTECTION_SOURCE)
    parent, final = verified_directory(SOURCE), verified_directory(FINAL)
    feature_protocol = verified_directory(FEATURE_SOURCE)
    protected = dict(protection["source_hashes"])
    for directory in [PROTECTION_SOURCE, SOURCE, FINAL]:
        protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in directory.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_door_joint_thermal.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    for key in ["development_days", "benchmark_days", "outer_folds"]:
        if parent[key] != final[key]:
            raise ValueError(f"Final benchmark has different {key}.")
    _, readings, events, intervals = load_inputs(ROOT / "data/events/prepared_v1")
    frame = pd.read_csv(FEATURE_SOURCE / "labeled_features.csv.gz", float_precision="round_trip")
    frame.timestamp_utc = pd.to_datetime(frame.timestamp_utc, format="mixed", utc=True)
    if len(frame) != 7158 or frame.timestamp_utc.duplicated().any():
        raise ValueError("The original verified labelled feature cache must remain unchanged.")
    intervals = intervals.copy()
    intervals["door_candidate"] = intervals.door_candidate.eq("True")
    frame = attach_context(frame, intervals)
    frame, _ = add_change_features(frame, feature_protocol["feature_sets"]["current_and_history"])
    history, long_columns, lag_error = build_long_history(readings)
    frame = frame.merge(history.reset_index(), on="timestamp_utc", how="inner", validate="one_to_one")
    eligibility_columns = sorted({column for columns in parent["candidates"].values() for column in columns})
    frame = frame[frame[eligibility_columns].notna().all(axis=1)].copy()
    frame[eligibility_columns] = frame[eligibility_columns].astype(float)
    known = frame[frame.door_label.notna()].copy()
    if len(known) != 7148 or len(readings) != 135342 or not np.isfinite(known[eligibility_columns]).all().all():
        raise ValueError("The original7148 labelled rows and135342 raw readings must remain unchanged.")
    specifications = build_specifications(parent["candidates"])
    for name, metrics in GAS_GROUPS.items():
        if specifications[name] != [column for metric in metrics for column in long_columns[metric]]:
            raise ValueError("The original door feature order changed.")
    known["cohort"] = np.where(known.day.isin(parent["development_days"]),
        "development_outer_CV_already_inspected", "original_four_benchmark_days_already_inspected")
    known["fold"] = -1
    partitions = []
    for fold, excluded in enumerate(parent["outer_folds"]):
        training_days = sorted(set(parent["development_days"]) - set(excluded))
        known.loc[known.day.isin(excluded), "fold"] = fold
        partitions.append({"fold": fold, "training_days": training_days, "validation_days": excluded,
            "cohort": "development_outer_CV_already_inspected"})
    partitions.append({"fold": -1, "training_days": parent["development_days"], "validation_days": parent["benchmark_days"],
        "cohort": "original_four_benchmark_days_already_inspected"})
    original = read_predictions(SOURCE)
    original = original[original.candidate.isin(CONTROLS)].copy()
    archived = read_predictions(FINAL)
    if set(archived.candidate) != set(FINAL_CANDIDATES):
        raise ValueError("Only the existing five retained primary streams plus updated ensemble are benchmarks.")
    for _, rows in pd.concat([original, archived], ignore_index=True).groupby("candidate"):
        validate_metadata(known, rows)
    for partition in partitions:
        training, validation = known[known.day.isin(partition["training_days"])], known[known.day.isin(partition["validation_days"])]
        if set(training.day) & set(validation.day) or training.door_label.nunique() != 2 or validation.empty:
            raise ValueError("The original labelled partition must remain eligible.")
    return known, readings, pure_actions(intervals, events), parent, final, specifications, original, archived, protected, partitions, lag_error


def build_tables(predictions, actions):
    states, days, folds, details = [], [], [], []
    for (candidate, cohort), rows in predictions.groupby(["candidate", "cohort"]):
        for scope, subset in [("all_known", rows), ("occupied_known", rows[rows.occupancy_count.gt(0)])]:
            states.append({"candidate": candidate, "cohort": cohort, "scope": scope, **summarize(subset)})
        for day, subset in rows.groupby("day"):
            days.append({"candidate": candidate, "cohort": cohort, "day": day, **summarize(subset)})
        for fold, subset in rows.groupby("fold"):
            folds.append({"candidate": candidate, "cohort": cohort, "fold": fold, **summarize(subset)})
        details.extend({"candidate": candidate, "cohort": cohort, **result} for result in action_results(rows, actions))
    states, days, details = pd.DataFrame(states), pd.DataFrame(days), pd.DataFrame(details)
    equal_day = days.groupby(["candidate", "cohort"]).agg(total_days=("day", "size"), two_state_days=("balanced_accuracy", "count"),
        mean_day_balanced_accuracy=("balanced_accuracy", "mean"), min_day_balanced_accuracy=("balanced_accuracy", "min")).reset_index()
    action_summary = details.groupby(["candidate", "cohort"]).agg(actions=("event_id", "size"),
        within_2min=("confirmed_2min", "sum"), within_5min=("confirmed_5min", "sum"),
        within_10min=("confirmed_10min", "sum"), within_15min=("confirmed_15min", "sum"),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    corrections, differences, paired_days = [], [], []
    target = predictions[predictions.candidate.eq(TARGET)]
    for reference, baseline in predictions[~predictions.candidate.eq(TARGET)].groupby("candidate"):
        validate_metadata(target, baseline)
        paired = target.merge(baseline, on=METADATA, suffixes=("_target", "_reference"), validate="one_to_one")
        for cohort, rows in paired.groupby("cohort"):
            for state, subset in [("all", rows), ("closed", rows[rows.door_label.eq(0)]), ("open", rows[rows.door_label.eq(1)])]:
                correct, before = subset.prediction_target.eq(subset.door_label), subset.prediction_reference.eq(subset.door_label)
                corrections.append({"reference": reference, "cohort": cohort, "state": state, "rows": len(subset),
                    "corrected_errors": int((correct & ~before).sum()), "introduced_errors": int((~correct & before).sum())})
            current = states[states.candidate.eq(TARGET) & states.cohort.eq(cohort) & states.scope.eq("all_known")].iloc[0]
            old = states[states.candidate.eq(reference) & states.cohort.eq(cohort) & states.scope.eq("all_known")].iloc[0]
            differences.append({"reference": reference, "cohort": cohort, **{f"{metric}_difference": current[metric] - old[metric]
                for metric in ["accuracy", "balanced_accuracy", "open_recall", "closed_recall", "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]}})
            for day, group in rows.groupby("day"):
                target_day = days[days.candidate.eq(TARGET) & days.day.eq(day)].iloc[0]
                baseline_day = days[days.candidate.eq(reference) & days.day.eq(day)].iloc[0]
                paired_days.append({"reference": reference, "cohort": cohort, "day": day, "rows": len(group),
                    "target_balanced_accuracy": target_day.balanced_accuracy, "reference_balanced_accuracy": baseline_day.balanced_accuracy,
                    "balanced_accuracy_difference": target_day.balanced_accuracy - baseline_day.balanced_accuracy})
    return {"state_metrics": states, "per_day_metrics": days, "per_fold_metrics": pd.DataFrame(folds), "equal_day_summary": equal_day,
        "action_details": details, "action_summary": action_summary, "target_corrections": pd.DataFrame(corrections),
        "target_differences": pd.DataFrame(differences), "paired_day_comparison": pd.DataFrame(paired_days)}


def write_report(tables):
    figure, axes = plt.subplots(1, 2, figsize=(16, 7))
    names = ["gas_only", "gas_plus_temperature", "gas_plus_humidity", "gas_plus_particles", TARGET, "all_measurements_long",
             PRIMARY["B"], PRIMARY["C"], PRIMARY["D"], PRIMARY["E"], BLEND]
    states = tables["state_metrics"].query("scope == 'all_known'")
    for axis, prefix, title in zip(axes, ["development", "original"], ["14 development dates: exploratory", "4 old benchmark dates: already inspected"]):
        rows = states[states.cohort.str.startswith(prefix)].set_index("candidate").loc[names]
        bars = axis.barh(range(len(names)), rows.balanced_accuracy * 100,
            color=["#b45309" if name == TARGET else "#2563eb" if name in CONTROLS else "#64748b" for name in names])
        axis.set_yticks(range(len(names)), [LABELS[name] for name in names], fontsize=9)
        axis.invert_yaxis()
        axis.set_xlim(0, 100)
        axis.set_xlabel("Balanced accuracy (%)")
        axis.set_title(title, fontsize=11)
        for bar, value in zip(bars, rows.balanced_accuracy * 100):
            axis.text(value + 0.6, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=9)
    figure.suptitle("One missing door input combination: gas + temperature + humidity, without particles")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(DESTINATION / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Door joint thermal check</title>",
        "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style><body>",
        "<h1>One fixed door check: gas + temperature + humidity, without particles</h1>",
        "<p>One new78-input condition, five refitted original logistic controls. Same7148 rows, labels, causal15-minute history, classifier settings and original date partitions. Six retained practical benchmarks use stored predictions only: no background retraining or new blend. The original particle control uses PM2.5/PM10; retained B uses PM1/PM2.5/PM10. Retained A duplicates the original gas condition as a provenance control and is omitted from the chart only.</p>",
        "<p>All dates repeatedly inspected: exploratory, not independent future-day, chronological or cross-room validation. No candidate selection, inner search, threshold or smoothing adjustment, new ensemble, occupancy fitting or deployment. Table rates are fractions; the chart uses percentages. Background startup history differs and is documented, but all evaluated labelled rows, folds and training/benchmark roles match.</p><img src='comparison.png' alt='The missing joint model against original controls and retained benchmarks'>"]
    for name in ["state_metrics", "equal_day_summary", "action_summary", "target_differences", "per_day_metrics"]:
        document.extend([f"<h2>{name.replace('_', ' ').title()}</h2><div class='scroll'>",
            tables[name].replace({"candidate": LABELS, "reference": LABELS}).round(5).to_html(index=False), "</div>"])
    document.append("<p>The original three-reading action rule and2/5/10/15-minute reporting remain unchanged. See README.md for interpretation. Occupancy background/time adjustment and ensembles remain separate deferred topics; older occupancy context work is not erased.</p></body></html>")
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="One missing gas+temperature+humidity door combination, no particles or new background.")
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    known, readings, actions, parent, final, specifications, original, archived, protected, partitions, lag_error = load_frozen()
    print(f"Validated one new78-input condition, five original controls, six stored final benchmarks,7148 rows,{len(protected)} protected entries.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
        "new_candidate": TARGET, "refitted_controls": CONTROLS, "candidates": specifications, "archived_benchmarks": FINAL_CANDIDATES,
        "classifier": parent["classifier"], "history": parent["history"], "feature_counts": {name: len(columns) for name, columns in specifications.items()},
        "development_days": parent["development_days"], "benchmark_days": parent["benchmark_days"], "outer_folds": parent["outer_folds"],
        "partitions": partitions, "known_rows": len(known), "raw_unique_readings": len(readings), "lag_max_target_error_seconds": lag_error,
        "reading_sources": json.loads((ROOT / "data/events/prepared_v1/manifest.json").read_text())["reading_sources"],
        "comparison": "One fixed joint condition; reproduce all five original controls, then compare matching retained A-E/updated-ensemble predictions without refitting them. Original gas+particles is PM2.5/PM10; final B adds PM1. Same exact7148 rows/labels/folds and separate development/old-benchmark roles.",
        "feature_source": "Reuse verified classification_trial_v1 labelled short-feature cache; rebuild long history only from the two explicit frozen label-manifest source CSVs. Do not call the old auto-discovering loader after newer backups have been added. Unchanged7148-row eligibility and five control reproductions are required.",
        "selection": "None: one predeclared new condition, no inner fits or revised ranking/threshold/ensemble.",
        "scope_limit": "No new sensor features, gas+thermal background variant, new family, hyperparameter, threshold, smoothing, ensemble, occupancy training or deployment.",
        "occupancy_followup": "Current extended PM1/PM1+T+H time/background adjustment and occupancy ensembles remain deferred for discussion after this door check. Older five-minute occupancy context/background work exists; do not describe it as never tried.",
        "limitation": "Repeatedly inspected exploratory date folds, not prospective, chronological, independent or cross-room validation. Practical benchmark differences include algorithm/background/ensemble changes, unlike matched measurement controls.",
        "source_hashes": protected, "script_sha256": checksum(Path(__file__)), "reference_score_tolerance": 1e-10}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    columns = sorted({column for candidate in specifications.values() for column in candidate})
    known[[*METADATA, "SEQ", *columns]].to_csv(DESTINATION / "labeled_features.csv.gz", index=False)
    pieces, fits = [], 0
    with threadpool_limits(limits=2):
        for partition in partitions:
            training = known[known.day.isin(partition["training_days"])]
            validation = known[known.day.isin(partition["validation_days"])]
            for candidate, inputs in specifications.items():
                predicted = fit_fixed(training, validation, inputs)
                fits += 1
                pieces.append(predicted.assign(candidate=candidate, fold=partition["fold"], cohort=partition["cohort"],
                    score_kind="uncalibrated_open_probability", prediction_source="refitted_original_logistic_recipe"))
            print(f"Completed original door partition {partition['fold']}; {len(validation)} excluded-day rows.", flush=True)
    predictions = pd.concat(pieces, ignore_index=True)
    reproduced, maximum_error = 0, 0.0
    for candidate in CONTROLS:
        current = predictions[predictions.candidate.eq(candidate)].sort_values("timestamp_utc").reset_index(drop=True)
        previous = original[original.candidate.eq(candidate)].sort_values("timestamp_utc").reset_index(drop=True)
        validate_metadata(previous, current)
        np.testing.assert_array_equal(current.prediction, previous.prediction)
        np.testing.assert_allclose(current.score, previous.score, rtol=0, atol=1e-10)
        maximum_error = max(maximum_error, float((current.score - previous.score).abs().max()))
        reproduced += len(current)
    archived = archived.merge(known[["timestamp_utc", "SEQ"]], on="timestamp_utc", validate="many_to_one")
    archived["prediction_source"] = "stored_retained_benchmark_not_refitted"
    predictions = pd.concat([predictions, archived], ignore_index=True)
    if len(predictions) != 85776 or predictions.duplicated(["candidate", "timestamp_utc"]).any() or fits != 24:
        raise ValueError("Exactly24 fits and12 complete7148-row streams are required.")
    tables = build_tables(predictions, actions)
    predictions.to_csv(DESTINATION / "predictions.csv.gz", index=False)
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    write_report(tables)
    verify_unchanged(protected)
    checks = {"classifier_fits": fits, "new_condition_fits": 4, "control_fits": 20, "inner_fits": 0,
        "refitted_control_rows_reproduced": reproduced, "maximum_reference_score_error": maximum_error,
        "stored_benchmark_rows": len(archived), "same_known_rows": len(known), "excluded_labelled_rows": 0,
        "training_only_preprocessing_checked": True, "protected_entries_unchanged": len(protected), "occupancy_retrained": False,
        "new_background_or_ensemble": False, "models_deployed": False}
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
        "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(tables["state_metrics"].query("scope == 'all_known'")[["candidate", "cohort", "accuracy", "balanced_accuracy", "closed_recall", "open_recall"]].round(5).to_string(index=False), flush=True)
    print("One fixed door check complete; all occupancy and previous door work preserved.", flush=True)


if __name__ == "__main__":
    main()
