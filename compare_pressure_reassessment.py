import argparse
import html
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from compare_door_background_models import fit_predict as fit_door
from compare_door_particle_sets import build_particle_history
from compare_door_sensor_selection import action_results, build_long_history
from compare_occupancy_classifier_families import FAMILY_SETTINGS, fit_predict as fit_occupancy
from compare_occupancy_history import METADATA, verify_unchanged
from compare_occupancy_particle_additions import merge_frozen_features
from compare_occupancy_moisture import metric_rows
from compare_occupancy_revisions import SCENARIOS, add_change_features, transition_results
from diagnose_door_model import attach_context, pure_actions, summarize
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum
from pressure_reassessment_features import build_pressure_history, pressure_columns
from train_experiment_models import METRICS


DESTINATION = ROOT / "models/pressure_reassessment_v2"
FAMILIES = ["logistic_regression", "random_forest", "gradient_boosting", "rbf_svm"]
LIMITATIONS = (
    "Board0036 only; frozen135342 raw readings throughNovember30. Repeatedly inspected historical date folds, "
    "not new prospective/chronological/cross-room validation. Pressure hypotheses specified before this run, "
    "but motivated by previous inspected results. No labels from unknown hours, no December13 tuning, no "
    "threshold/hyperparameter/smoothing/ensemble search. All variants refit on matched rows; no dashboard deployment. "
    "No universal selected-model accuracy is estimated by picking the highest cell of this comparison."
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_frame(path):
    frame = pd.read_csv(path, float_precision="round_trip", low_memory=False)
    frame.timestamp_utc = pd.to_datetime(frame.timestamp_utc, format="mixed", utc=True)
    return frame


def load_door_inputs():
    directories = ["classification_trial_v1", "door_feature_comparison_v1", "door_joint_thermal_v1",
                   "door_particle_sets_v1", "door_background_models_v1", "occupancy_history_v1",
                   "occupancy_particle_sets_v1", "occupancy_joint_thermal_v1", "occupancy_sensor_groups_v1"]
    for name in directories:
        directory = ROOT / "models" / name
        manifest = read_json(directory / "manifest.json")
        for relative, expected in manifest["outputs"].items():
            if checksum(directory / relative) != expected:
                raise ValueError(f"Archived model artifact changed: {name}/{relative}")
    parent = read_json(ROOT / "models/door_joint_thermal_v1/protocol.json")
    _, raw, events, intervals = load_inputs(ROOT / "data/events/prepared_v1")
    frame = read_frame(ROOT / "models/classification_trial_v1/labeled_features.csv.gz")
    intervals["door_candidate"] = intervals.door_candidate.eq("True")
    frame = attach_context(frame, intervals)
    feature_protocol = read_json(ROOT / "models/classification_trial_v1/protocol.json")
    frame, _ = add_change_features(frame, feature_protocol["feature_sets"]["current_and_history"])
    history, _, _ = build_long_history(raw)
    frame = frame.merge(history.reset_index(), on="timestamp_utc", validate="one_to_one")
    columns = sorted({column for values in parent["candidates"].values() for column in values})
    frame = frame[frame[columns].notna().all(axis=1) & frame.door_label.notna()].copy()
    frame[columns] = frame[columns].astype(float)
    if len(frame) != 7148 or len(raw) != 135342:
        raise ValueError("The frozen door/readings cohort changed.")
    return frame, raw, pure_actions(intervals, events), parent, parent["partitions"]


def add_spec(specs, name, columns, reference=None, family="logistic_regression", history="15min", context=False):
    if name in specs or not columns or len(columns) != len(set(columns)):
        raise ValueError("Candidate names and feature columns must be unique.")
    specs[name] = {"columns": list(columns), "family": family, "reference": reference, "history": history,
                   "sensor_set": name, "feature_count": len(columns), "context": context,
                   "contains_pressure": any("PRESS__" in column for column in columns)}


def add_pair(specs, name, columns, extra, **options):
    add_spec(specs, name, columns, **options)
    add_spec(specs, name + "__plus_pressure", [*columns, *extra], reference=name, **options)


def door_specifications(frame, parent, pressure):
    specs = {}
    long_pressure = [column for column in pressure if column.startswith("long__PRESS__")]
    if len(long_pressure) != 13:
        raise ValueError("Exactly thirteen analogous door pressure-history features are required.")
    add_spec(specs, "pressure_only_long", long_pressure)
    add_spec(specs, "pressure_only_changes_5min", pressure_columns("5min"), history="5min")
    add_spec(specs, "pressure_only_changes_15min", pressure_columns("15min"))
    add_spec(specs, "pressure_only_level", ["PRESS__current"])
    groups = {"voc": ["VOC"], "gas": ["VOC", "NOx"], "temperature": ["BME_T", "SEN_T"],
              "humidity": ["BME_H", "SEN_H"], "thermal": ["BME_T", "BME_H", "SEN_T", "SEN_H"],
              "particles": ["PM2.5", "PM10"], "pm1": ["PM1"],
              "gas_particles": ["VOC", "NOx", "PM2.5", "PM10"],
              "gas_pm1": ["VOC", "NOx", "PM1"],
              "gas_all_retained_particles": ["VOC", "NOx", "PM1", "PM2.5", "PM10"],
              "gas_thermal": ["VOC", "NOx", "BME_T", "SEN_T", "BME_H", "SEN_H"],
              "all_original": list(METRICS)}
    for name, metrics in groups.items():
        columns = [column for metric in metrics for column in frame if column.startswith(f"long__{metric}__")]
        if len(columns) != 13 * len(metrics):
            raise ValueError(f"Incomplete original door history: {name}")
        add_pair(specs, name, columns, long_pressure)
    short = read_json(ROOT / "models/door_feature_comparison_v1/protocol.json")["feature_sets"]
    short_pressure = ["PRESS__current", "PRESS__mean_1min", "PRESS__std_1min", "PRESS__mean_5min", "PRESS__std_5min"]
    add_pair(specs, "all_original_history_5min", short["history"], short_pressure, history="5min")
    add_pair(specs, "all_original_combined_5min", short["combined"],
             [*short_pressure, "PRESS__minus_mean_1min", "PRESS__minus_mean_5min"], history="5min")
    for name in ["gas", "gas_all_retained_particles"]:
        add_spec(specs, name + "__plus_pressure_changes_only", [*specs[name]["columns"], *pressure_columns("15min")], reference=name)
        for family in FAMILIES[1:]:
            add_pair(specs, family + "__" + name, specs[name]["columns"], long_pressure, family=family)
    background_protocol = read_json(ROOT / "models/door_background_models_v1/protocol.json")
    for family, group in [("logistic_regression", "gas"), ("gradient_boosting", "gas_particles")]:
        previous = f"{family}__{group}__background"
        add_pair(specs, previous, background_protocol["feature_columns"][previous], long_pressure,
                 family=family, context=True)
    return specs


def occupancy_specifications(frame):
    specs = {}
    parent = read_json(ROOT / "models/occupancy_history_v1/protocol.json")
    particle_parent = read_json(ROOT / "models/occupancy_particle_sets_v1/protocol.json")
    group_measurements = {"gas": ["VOC", "NOx"], "temperature": ["BME_T", "SEN_T"],
                          "humidity": ["BME_H", "SEN_H"], "thermal": ["BME_T", "BME_H", "SEN_T", "SEN_H"],
                          "all_original": list(METRICS)}
    for history, parent_name in [("5min", "changes_5min"), ("15min", "changes_5min_plus_10_15min")]:
        extra = pressure_columns(history)
        add_spec(specs, history + "__pressure_only", extra, history=history)
        add_spec(specs, history + "__pressure_only_with_level", pressure_columns(history, True), history=history)
        conditions = {}
        for name, measurements in group_measurements.items():
            contrasts = [f"SEN_minus_BME_{quantity}" for quantity in ["T", "H"]
                         if {f"BME_{quantity}", f"SEN_{quantity}"}.issubset(measurements)]
            conditions[name] = [column for column in parent["features"][parent_name]
                                if column.split("__")[0] in measurements or column in contrasts]
        for name in ["pm1", "pm25_pm10", "all_particles"]:
            conditions[name] = particle_parent["candidates"][history + "__" + name]["columns"]
        for particle in ["pm1", "pm25_pm10"]:
            for addition in ["gas", "temperature", "humidity", "thermal"]:
                supporting = [*conditions["temperature"], *conditions["humidity"]] if addition == "thermal" else conditions[addition]
                conditions[particle + "_" + addition] = [*conditions[particle], *supporting]
        for name, columns in conditions.items():
            add_pair(specs, history + "__" + name, columns, extra, history=history)
        for name in ["pm1", "pm1_thermal"]:
            base = history + "__" + name
            add_spec(specs, base + "__plus_pressure_and_level", [*conditions[name], *pressure_columns(history, True)],
                     reference=base, history=history)
    for name in ["pm1", "pm1_thermal"]:
        base = "15min__" + name
        for family in FAMILIES[1:]:
            add_pair(specs, family + "__" + base, specs[base]["columns"], pressure_columns("15min"), family=family)
    for name, spec in specs.items():
        if not set(spec["columns"]).issubset(frame):
            raise ValueError(f"Missing occupancy features for {name}.")
    return specs, parent


def protect_existing():
    protected = {}
    for directory in ["data", "models", "reports", "LOST DATA", "KIOS", "dashboard", "dashboard_mockup", "THESIS SUBMISSION"]:
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and not path.is_relative_to(DESTINATION):
                protected[path.relative_to(ROOT).as_posix()] = checksum(path)
    for path in ROOT.glob("*.py"):
        protected[path.name] = checksum(path)
    return protected


def attach_pressure(frame, pressure, required):
    output = frame.merge(pressure, on="timestamp_utc", how="left", validate="one_to_one")
    finite = np.isfinite(output[required].to_numpy(dtype=float)).all(axis=1)
    eligible = finite & output.pressure_ready_15min.fillna(False)
    audit = {"original_rows": len(frame), "eligible_rows": int(eligible.sum()), "excluded_rows": int((~eligible).sum())}
    if not eligible.all():
        raise ValueError(f"Pressure changes the frozen cohort: {audit}; declare matched controls before proceeding.")
    return output, audit


def context_features(frame, forecasts, context):
    columns = [column for column in forecasts if column.startswith("background_error__")]
    selected = forecasts.loc[forecasts.context.eq(context), ["timestamp_utc", *columns]]
    output = frame.merge(selected, on="timestamp_utc", how="left", validate="one_to_one")
    if not np.isfinite(output[columns]).all().all():
        raise ValueError("Frozen fold-specific background context is missing.")
    return output


def fit_door_candidate(training, validation, spec):
    columns = spec["columns"]
    if not np.isfinite(training[columns]).all().all() or not np.isfinite(validation[columns]).all().all():
        raise ValueError("Do not impute newly missing pressure or history.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline, predictions = fit_door(training, validation, spec, columns)
    if "scaler" in pipeline.named_steps:
        np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, training[columns].mean(), rtol=1e-12, atol=1e-12)
    return predictions


def compare_to_archive(current, archived, current_name, previous_name, task):
    first = current.loc[current.candidate.eq(current_name)].sort_values(
        (["scenario"] if task == "occupancy" else []) + ["timestamp_utc"]).reset_index(drop=True)
    second = archived.loc[archived.candidate.eq(previous_name)].sort_values(
        (["scenario"] if task == "occupancy" else []) + ["timestamp_utc"]).reset_index(drop=True)
    keys = [*METADATA, "scenario", "fold", "prediction"] if task == "occupancy" else [
        "timestamp_utc", "day", "door_label", "occupancy_count", "cohort", "fold", "prediction"]
    pd.testing.assert_frame_equal(first[keys], second[keys], check_dtype=False)
    score = "occupied_score_uncalibrated" if task == "occupancy" else "score"
    np.testing.assert_allclose(first[score], second[score], atol=1e-10, rtol=1e-10)
    return len(first)


def door_tables(predictions, actions):
    states, days, folds, details = [], [], [], []
    for (candidate, cohort), rows in predictions.groupby(["candidate", "cohort"]):
        identity = {"candidate": candidate, "cohort": cohort}
        for scope, subset in [("all_known", rows), ("occupied_known", rows[rows.occupancy_count.gt(0)])]:
            states.append({**identity, "scope": scope, **summarize(subset)})
        for day, subset in rows.groupby("day"):
            days.append({**identity, "day": day, **summarize(subset)})
        for fold, subset in rows.groupby("fold"):
            folds.append({**identity, "fold": fold, **summarize(subset)})
        details.extend({**identity, **value} for value in action_results(rows, actions))
    states, days, details = pd.DataFrame(states), pd.DataFrame(days), pd.DataFrame(details)
    summary = details.groupby(["candidate", "cohort"]).agg(actions=("event_id", "size"),
        within_5min=("confirmed_5min", "sum"), within_15min=("confirmed_15min", "sum"),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    equal = days.groupby(["candidate", "cohort"]).balanced_accuracy.agg(
        two_state_days="count", equal_day_mean_balanced_accuracy="mean").reset_index()
    return {"comparison": states, "per_day": days, "per_fold": pd.DataFrame(folds), "event_response": details,
            "event_summary": summary, "equal_day_summary": equal}


def occupancy_tables(predictions, events):
    pooled, days, folds, actions, intervals, contexts = [], [], [], [], [], []
    for (scenario, candidate), rows in predictions.groupby(["scenario", "candidate"]):
        rows = rows.sort_values("timestamp_utc")
        if rows.timestamp_utc.duplicated().any():
            raise ValueError("Duplicate excluded-day occupancy prediction.")
        identity = {"scenario": scenario, "candidate": candidate}
        pooled.append({**identity, **metric_rows(rows)})
        for day, selected in rows.groupby("day"):
            days.append({**identity, "day": day, **metric_rows(selected)})
        for fold, selected in rows.groupby("fold"):
            folds.append({**identity, "fold": fold, **metric_rows(selected)})
        for interval, selected in rows.groupby("interval"):
            intervals.append({**identity, "interval": interval, "day": selected.day.iloc[0],
                "evidence": selected.evidence.iloc[0], "state": int(selected.label.iloc[0]), "rows": len(selected),
                "correct_fraction": float(selected.prediction.eq(selected.label).mean())})
        for context, selected in rows.groupby("door_context"):
            contexts.append({**identity, "door_context": context, **metric_rows(selected)})
        actions.extend({**identity, **value} for value in transition_results(rows, events))
    daily, details = pd.DataFrame(days), pd.DataFrame(actions)
    equal = daily.groupby(["scenario", "candidate"]).balanced_accuracy.agg(
        days_with_both_classes="count", equal_day_mean_balanced_accuracy="mean").reset_index()
    summary = details.groupby(["scenario", "candidate", "new_state"]).agg(eligible_actions=("event_id", "size"),
        confirmed_within_5min=("status", lambda values: values.eq("confirmed_3_readings").sum()),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    return {"comparison": pd.DataFrame(pooled), "per_day": daily, "per_fold": pd.DataFrame(folds),
            "event_response": details, "event_summary": summary, "equal_day_summary": equal,
            "per_interval": pd.DataFrame(intervals), "door_context": pd.DataFrame(contexts)}


def paired_results(predictions, specs, task):
    identities = ["scenario"] if task == "occupancy" else ["cohort"]
    truth = "label" if task == "occupancy" else "door_label"
    corrections, days = [], []
    for name, spec in specs.items():
        reference = spec["reference"]
        if reference is None:
            continue
        target = predictions[predictions.candidate.eq(name)]
        control = predictions[predictions.candidate.eq(reference)]
        keys = [*identities, "timestamp_utc", "day", "fold", truth]
        paired = target.merge(control, on=keys, suffixes=("_new", "_old"), validate="one_to_one")
        if len(paired) != len(target) or len(paired) != len(control):
            raise ValueError("Pairwise comparison cohorts differ.")
        for group, rows in paired.groupby(identities):
            group = group if isinstance(group, tuple) else (group,)
            identity = {**dict(zip(identities, group)), "candidate": name, "reference": reference}
            for state, selected in [("all", rows), ("state0", rows[rows[truth].eq(0)]), ("state1", rows[rows[truth].eq(1)])]:
                good = selected.prediction_new.eq(selected[truth])
                previous = selected.prediction_old.eq(selected[truth])
                corrections.append({**identity, "state": state, "rows": len(selected),
                    "corrected_errors": int((good & ~previous).sum()), "introduced_errors": int((~good & previous).sum())})
            for day, selected in rows.groupby("day"):
                balanced = []
                for version in ["new", "old"]:
                    recalls = [selected.loc[selected[truth].eq(state), f"prediction_{version}"].eq(state).mean() for state in [0, 1]]
                    balanced.append(float(np.mean(recalls)))
                days.append({**identity, "day": day, "balanced_accuracy_difference": balanced[0] - balanced[1],
                             "accuracy_difference": float(selected.prediction_new.eq(selected[truth]).mean() - selected.prediction_old.eq(selected[truth]).mean())})
    daily = pd.DataFrame(days)
    consistency = daily.groupby([*identities, "candidate", "reference"]).balanced_accuracy_difference.agg(
        paired_two_state_days="count", mean_day_difference="mean", minimum_day_difference="min",
        days_improved=lambda values: int(values.gt(1e-12).sum()), days_worsened=lambda values: int(values.lt(-1e-12).sum())).reset_index()
    return {"pressure_corrections": pd.DataFrame(corrections), "paired_day_differences": daily, "paired_day_consistency": consistency}


def save_tables(directory, tables):
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)


def draw_results(door, occupancy):
    selected = ["pressure_only_long", "gas", "gas__plus_pressure", "gas_all_retained_particles",
                "gas_all_retained_particles__plus_pressure", "all_original", "all_original__plus_pressure",
                "logistic_regression__gas__background", "logistic_regression__gas__background__plus_pressure",
                "gradient_boosting__gas_particles__background", "gradient_boosting__gas_particles__background__plus_pressure"]
    labels = ["Pressure alone", "Gas", "Gas + pressure", "Gas + PM1/2.5/10", "Gas + PM1/2.5/10 + pressure",
              "Original8 channels", "Original8 + pressure", "Gas + background", "Gas + background + pressure",
              "Boosting gas/particles/background", "Same boosting + pressure"]
    figure, axis = plt.subplots(figsize=(11, 6))
    rows = door.query("scope == 'all_known'")
    matrix = rows.pivot(index="candidate", columns="cohort", values="balanced_accuracy").reindex(selected)
    positions = np.arange(len(selected))
    for offset, cohort in enumerate(matrix.columns):
        values = matrix[cohort].to_numpy() * 100
        axis.barh(positions + (offset - 0.5) * 0.36, values, height=0.36,
                  label="Development dates" if cohort.startswith("development") else "Old benchmark dates")
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Balanced accuracy (%) - exploratory, repeatedly inspected dates")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(DESTINATION / "door_pressure.png", dpi=140)
    plt.close(figure)
    selected = ["15min__pressure_only", "15min__pm1", "15min__pm1__plus_pressure", "15min__pm1_thermal",
                "15min__pm1_thermal__plus_pressure", "15min__all_original", "15min__all_original__plus_pressure"]
    matrix = occupancy.pivot(index="candidate", columns="scenario", values="balanced_accuracy").reindex(
        index=selected, columns=list(SCENARIOS)) * 100
    figure, axis = plt.subplots(figsize=(10, 5))
    picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap="viridis", aspect="auto")
    axis.set_xticks(range(3), ["Original", "+ recalled", "+ all likely"])
    axis.set_yticks(range(len(selected)), [name.replace("15min__", "").replace("__plus_", " + ").replace("_", " ") for name in selected])
    for row in range(len(selected)):
        for column in range(3):
            value = matrix.iloc[row, column]
            axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="white" if value < 50 else "black")
    axis.set_title("Occupancy: extended history; different label-evidence scenarios")
    figure.colorbar(picture, ax=axis, label="Balanced accuracy (%)")
    figure.tight_layout()
    figure.savefig(DESTINATION / "occupancy_pressure.png", dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Frozen exploratory pressure reassessment for both room-state tasks.")
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    if DESTINATION.exists():
        raise FileExistsError("Existing run is immutable; inspect or choose a separate explicitly versioned protocol.")
    protected = protect_existing()
    door, raw, actions, door_parent, door_partitions = load_door_inputs()
    pressure, pressure_audit = build_pressure_history(raw)
    required = [*pressure_columns("15min"), *[column for column in pressure if column.startswith("long__PRESS__")]]
    door, door_eligibility = attach_pressure(door, pressure, required)
    pm1, _ = build_particle_history(raw, "PM1")
    door = door.merge(pm1.reset_index(), on="timestamp_utc", validate="one_to_one")
    door_specs = door_specifications(door, door_parent, pressure)
    history = read_frame(ROOT / "models/occupancy_history_v1/labeled_features.csv.gz")
    particles = read_frame(ROOT / "models/occupancy_particle_sets_v1/labeled_particle_features.csv.gz")
    occupancy = merge_frozen_features(history, particles)
    occupancy, occupancy_eligibility = attach_pressure(occupancy, pressure, required)
    occupancy_specs, occupancy_parent = occupancy_specifications(occupancy)
    partitions = read_json(ROOT / "models/occupancy_joint_thermal_v1/protocol.json")["fold_partitions"]
    for partition in partitions:
        rows = occupancy[occupancy.evidence.isin(SCENARIOS[partition["scenario"]])]
        if len(rows[rows.day.isin(partition["outer_training_days"])]) != partition["training_rows"] or len(
                rows[rows.day.isin(partition["outer_validation_days"])]) != partition["validation_rows"]:
            raise ValueError("Occupancy fold counts changed.")
    forecasts = read_frame(ROOT / "models/door_background_models_v1/labelled_forecasts_by_context.csv.gz")
    print(f"Validated {len(door_specs)} door and {len(occupancy_specs)} occupancy fixed configurations; no cohort exclusions.", flush=True)
    if arguments.check_only:
        verify_unchanged(protected)
        return
    DESTINATION.mkdir()
    for task in ["door", "occupancy"]:
        (DESTINATION / task).mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "declared_before_classifier_fitting",
        "board": "0036", "pressure_unit": "hPa", "pressure_kind": "absolute barometric, not differential or water-vapour pressure",
        "door_candidates": door_specs, "occupancy_candidates": occupancy_specs, "door_partitions": door_partitions,
        "occupancy_partitions": partitions, "scenarios": occupancy_parent["scenarios"],
        "pressure_raw_audit": pressure_audit, "door_eligibility": door_eligibility, "occupancy_eligibility": occupancy_eligibility,
        "raw_unique_readings": len(raw), "family_settings": FAMILY_SETTINGS, "sklearn_version": sklearn.__version__,
        "selection": "None. Fixed pressure-alone and matched additions declared before fitting. Report all candidates; no automated selector or final deployment winner. Old door benchmark is a secondary inspected diagnostic, never used to tune.",
        "background_scope": "Append pressure histories to the two retained background recipes using their exact saved fold-specific gas/particle residuals. No new pressure forecaster or background tuning.",
        "history": "Past/current only; right-closed time windows, sample std ddof1; original eight-channel validity plus finite300-1100hPa pressure. Reset after invalid packet, gap>45sec, or UTC date change. Same common15min-ready rows for5min/extended comparisons. Point lags at/before target with <=45sec error.",
        "limitations": LIMITATIONS, "protected_sha256": protected}
    (DESTINATION / "protocol_before_fitting.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    door_parts, occupancy_parts = [], []
    with threadpool_limits(limits=2):
        for partition in door_partitions:
            context = "final" if partition["fold"] == -1 else f"outer{partition['fold']}"
            context_rows = door[door.day.isin([*partition["training_days"], *partition["validation_days"]])]
            contextual = context_features(context_rows, forecasts, context)
            for name, spec in door_specs.items():
                frame = contextual if spec["context"] else door
                training = frame[frame.day.isin(partition["training_days"])]
                validation = frame[frame.day.isin(partition["validation_days"])]
                predicted = fit_door_candidate(training, validation, spec)
                door_parts.append(predicted.assign(candidate=name, cohort=partition["cohort"], fold=partition["fold"]))
            print(f"Door partition{partition['fold']} complete ({len(door_specs)} fits).", flush=True)
        for partition in partitions:
            scenario, fold = partition["scenario"], partition["outer_fold"]
            rows = occupancy[occupancy.evidence.isin(SCENARIOS[scenario])]
            training = rows[rows.day.isin(partition["outer_training_days"]) ]
            validation = rows[rows.day.isin(partition["outer_validation_days"]) ]
            for name, spec in occupancy_specs.items():
                _, predicted = fit_occupancy(training, validation, spec)
                occupancy_parts.append(predicted.assign(candidate=name, scenario=scenario, fold=fold, selected_source=name))
            print(f"Occupancy {scenario} fold{fold + 1}/8 complete ({len(occupancy_specs)} fits).", flush=True)
    door_predictions, occupancy_predictions = pd.concat(door_parts, ignore_index=True), pd.concat(occupancy_parts, ignore_index=True)
    reproduced = {}
    door_archives = [("gas", "gas_only"), ("gas_particles", "gas_plus_particles"), ("gas_thermal", "gas_plus_temperature_humidity"),
                     ("all_original", "all_measurements_long")]
    archive = read_frame(ROOT / "models/door_joint_thermal_v1/predictions.csv.gz")
    for current, previous in door_archives:
        reproduced["door_" + current] = compare_to_archive(door_predictions, archive, current, previous, "door")
    archive = read_frame(ROOT / "models/door_particle_sets_v1/predictions.csv.gz")
    reproduced["door_retained_particle"] = compare_to_archive(door_predictions, archive, "gas_all_retained_particles", "gas_plus_pm1_pm25_pm10", "door")
    archive = read_frame(ROOT / "models/door_background_models_v1/predictions.csv.gz")
    for name in ["logistic_regression__gas__background", "gradient_boosting__gas_particles__background"]:
        reproduced[name] = compare_to_archive(door_predictions, archive, name, name, "door")
    archive = read_frame(ROOT / "models/occupancy_joint_thermal_v1/out_of_fold_predictions.csv.gz")
    for current, previous in [("15min__pm1", "15min__pm1"), ("15min__pm1_thermal", "15min__pm1__plus_temperature_humidity")]:
        reproduced["occupancy_" + current] = compare_to_archive(occupancy_predictions, archive, current, previous, "occupancy")
    archive = read_frame(ROOT / "models/occupancy_sensor_groups_v1/out_of_fold_predictions.csv.gz")
    for history_name in ["5min", "15min"]:
        reproduced["occupancy_" + history_name + "_all"] = compare_to_archive(
            occupancy_predictions, archive, history_name + "__all_original", history_name + "__all", "occupancy")
    events = pd.read_csv(ROOT / "data/events/prepared_v1/event_audit.csv", dtype="string", keep_default_na=False)
    door_reports = door_tables(door_predictions, actions)
    occupancy_reports = occupancy_tables(occupancy_predictions, events)
    for task, predictions, specifications, reports in [("door", door_predictions, door_specs, door_reports),
                                                       ("occupancy", occupancy_predictions, occupancy_specs, occupancy_reports)]:
        reports.update(paired_results(predictions, specifications, task))
        predictions.to_csv(DESTINATION / task / "predictions.csv.gz", index=False)
        save_tables(DESTINATION / task, reports)
    door.to_csv(DESTINATION / "door/labeled_features.csv.gz", index=False)
    occupancy.to_csv(DESTINATION / "occupancy/labeled_features.csv.gz", index=False)
    draw_results(door_reports["comparison"], occupancy_reports["comparison"])
    document = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Pressure reassessment</title>",
        "<style>body{font:16px/1.5 system-ui;margin:30px;color:#172235}table{border-collapse:collapse;font-size:12px}th,td{border:1px solid #ccc;padding:5px}.scroll{overflow:auto}img{max-width:100%}</style>",
        "<h1>Pressure: matched historical door and occupancy comparisons</h1>", f"<p>{html.escape(LIMITATIONS)}</p>",
        "<p>CSV scores are fractions; charts use percentages. Each occupancy evidence scenario refits models using different labels. Background residuals are frozen and context-specific. No pressure-specific background forecast was fitted. No final estimators were saved or deployed.</p>"]
    for task, reports in [("door", door_reports), ("occupancy", occupancy_reports)]:
        document += [f"<h2>{task.title()}</h2>", f"<img src='{task}_pressure.png' alt='{task} representative pressure comparisons'>"]
        for name in ["comparison", "equal_day_summary", "event_summary", "paired_day_consistency", "pressure_corrections"]:
            document += [f"<h3>{name.replace('_', ' ').title()}</h3><div class='scroll'>", reports[name].round(5).to_html(index=False), "</div>"]
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")
    verify_unchanged(protected)
    checks = {"door_fits": len(door_partitions) * len(door_specs), "occupancy_fits": len(partitions) * len(occupancy_specs),
        "reproduced_archived_predictions": reproduced, "protected_files_unchanged": len(protected), "models_deployed": False,
        "door_labelled_rows": len(door), "occupancy_labelled_union_rows": len(occupancy), "excluded_rows": 0}
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_pressure_comparison", "models_deployed": False,
                "outputs": {path.relative_to(DESTINATION).as_posix(): checksum(path) for path in DESTINATION.rglob("*") if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
