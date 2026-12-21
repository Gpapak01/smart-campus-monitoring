import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from compare_occupancy_revisions import SCENARIOS, add_change_features, evaluate_rows, revised_intervals, transition_results
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import METRICS, fit_pipeline, make_features


SOURCES = {
    "magnus_and_absolute_humidity": "https://sensirion.com/media/documents/93DDF09D/62737129/GF_AN_SFM-25_Reference_And_Flow_Conversions_D1.pdf",
    "mixing_ratio": "https://docs.vaisala.com/r/M210912EN-J/en-US/GUID-8F8C9ECE-FFD9-4F6F-9F11-D94CF9122735",
}
MOISTURE_METRICS = ["BME_AH", "SEN_AH", "BME_W", "SEN_W"]
FEATURE_TITLES = {
    "changes": "Previous sensor-change features",
    "changes_plus_pressure": "Previous + pressure control",
    "changes_plus_absolute_humidity": "Previous + absolute humidity",
    "changes_plus_humidity_ratio": "Previous + humidity ratio",
}


def calculate_moisture(temperature, humidity, pressure):
    temperature_values = np.asarray(temperature, dtype=float)
    humidity_values = np.asarray(humidity, dtype=float)
    pressure_values = np.asarray(pressure, dtype=float)
    valid_pair = (
        np.isfinite(temperature_values) & np.isfinite(humidity_values)
        & (temperature_values >= -40) & (temperature_values <= 85)
        & (humidity_values >= 0) & (humidity_values <= 100)
    )
    saturation = 6.112 * np.exp(17.62 * temperature_values / (243.12 + temperature_values))
    vapor = np.where(valid_pair, humidity_values * saturation / 100, np.nan)
    absolute = 216.7 * vapor / (273.15 + temperature_values)
    valid_pressure = (
        valid_pair & np.isfinite(pressure_values) & (pressure_values >= 300)
        & (pressure_values <= 1100) & (pressure_values > vapor)
    )
    ratio = np.full_like(vapor, np.nan)
    np.divide(621.99 * vapor, pressure_values - vapor, out=ratio, where=valid_pressure)
    return pd.DataFrame({"vapor_hpa": vapor, "absolute_g_m3": absolute, "ratio_g_kg": ratio})


def build_moisture_history(raw):
    frame = raw.sort_values("timestamp_utc").reset_index(drop=True).copy()
    if not frame["ID"].eq(36).all() or not frame["timestamp_utc"].is_unique:
        raise ValueError("Only unique readings from board 0036 are permitted.")
    for metric in [*METRICS, "PRESS"]:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame["PRESS__current"] = frame["PRESS"]
    for sensor in ["BME", "SEN"]:
        derived = calculate_moisture(frame[f"{sensor}_T"], frame[f"{sensor}_H"], frame["PRESS"])
        frame[f"{sensor}_AH__current"] = derived["absolute_g_m3"]
        frame[f"{sensor}_W__current"] = derived["ratio_g_kg"]
    sen_columns = ["PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx", "SEN_T", "SEN_H"]
    invalid = frame[sen_columns].eq(0).all(axis=1)
    invalid |= ~np.isfinite(frame[METRICS]).all(axis=1)
    invalid |= ~frame["BME_H"].between(0, 100) | ~frame["SEN_H"].between(0, 100)
    invalid |= ~frame["BME_T"].between(-40, 85) | ~frame["SEN_T"].between(-40, 85)
    invalid |= frame[["PM2.5", "PM10"]].lt(0).any(axis=1)
    current_columns = [f"{metric}__current" for metric in ["PRESS", *MOISTURE_METRICS]]
    invalid |= ~np.isfinite(frame[current_columns]).all(axis=1)
    day = frame["timestamp_utc"].dt.strftime("%Y-%m-%d")
    breaks = (
        frame["timestamp_utc"].diff().dt.total_seconds().gt(45) | day.ne(day.shift())
        | invalid | invalid.shift(fill_value=True)
    )
    frame["moisture_segment"] = breaks.cumsum()
    features = {metric: [f"{metric}__current"] for metric in ["PRESS", *MOISTURE_METRICS]}
    pieces = []
    for _, segment in frame.loc[~invalid].groupby("moisture_segment", sort=False):
        values = segment.set_index("timestamp_utc")[current_columns]
        piece = values.copy()
        for minutes in [1, 5]:
            means = values.rolling(f"{minutes}min", min_periods=2).mean()
            for metric in features:
                name = f"{metric}__minus_mean_{minutes}min"
                piece[name] = values[f"{metric}__current"] - means[f"{metric}__current"]
                if name not in features[metric]:
                    features[metric].append(name)
        variability = values.rolling("5min", min_periods=2).std()
        for metric in features:
            name = f"{metric}__std_5min"
            piece[name] = variability[f"{metric}__current"]
            if name not in features[metric]:
                features[metric].append(name)
        piece["moisture_ready"] = (piece.index - piece.index[0]).total_seconds() >= 300
        pieces.append(piece.reset_index())
    if not pieces:
        raise ValueError("No valid moisture history is available.")
    return pd.concat(pieces, ignore_index=True), features, int(invalid.sum())


def numerical_checks():
    reference = calculate_moisture([20, 20, 20, 20], [50, 0, 100, -1], [1013.25] * 4)
    assert np.isclose(reference.loc[0, "vapor_hpa"], 11.6629801, atol=0.00001)
    assert np.isclose(reference.loc[0, "absolute_g_m3"], 8.62141494, atol=0.00001)
    assert np.isclose(reference.loc[0, "ratio_g_kg"], 7.24276259, atol=0.00001)
    assert reference.loc[1, ["absolute_g_m3", "ratio_g_kg"]].eq(0).all()
    assert reference.loc[3].isna().all()
    humidity_after_warming = 50 * np.exp(17.62 * 20 / (243.12 + 20) - 17.62 * 25 / (243.12 + 25))
    warmed = calculate_moisture([25], [humidity_after_warming], [1013.25])
    assert np.isclose(warmed.loc[0, "ratio_g_kg"], reference.loc[0, "ratio_g_kg"])
    lower_pressure = calculate_moisture([20], [50], [900])
    assert lower_pressure.loc[0, "ratio_g_kg"] > reference.loc[0, "ratio_g_kg"]
    assert np.isclose(lower_pressure.loc[0, "absolute_g_m3"], reference.loc[0, "absolute_g_m3"])
    bad_pressure = calculate_moisture([20], [50], [0])
    assert np.isnan(bad_pressure.loc[0, "ratio_g_kg"])
    timestamps = pd.date_range("2026-11-01T10:00:00Z", periods=30, freq="30s")
    synthetic = pd.DataFrame({"timestamp_utc": timestamps, "ID": 36, "PRESS": 1000.0,
                              "PM1": 1.0, "PM4": 1.0, **{metric: 1.0 for metric in METRICS}})
    synthetic[["BME_T", "SEN_T"]] = 20.0
    synthetic[["BME_H", "SEN_H"]] = 50.0
    history, features, _ = build_moisture_history(synthetic)
    cutoff = timestamps[15]
    changed = synthetic.copy()
    changed.loc[changed["timestamp_utc"] > cutoff, "BME_H"] = 80.0
    changed_history, _, _ = build_moisture_history(changed)
    pd.testing.assert_frame_equal(history[history["timestamp_utc"] <= cutoff], changed_history[changed_history["timestamp_utc"] <= cutoff])
    broken = synthetic.copy()
    broken.loc[16:, "timestamp_utc"] += pd.Timedelta(minutes=2)
    broken_history, _, _ = build_moisture_history(broken)
    assert not broken_history.loc[broken_history["timestamp_utc"].eq(broken.loc[16, "timestamp_utc"]), "moisture_ready"].item()
    midnight = synthetic.copy()
    midnight["timestamp_utc"] = pd.date_range("2026-11-01T23:55:00Z", periods=30, freq="30s")
    midnight_history, _, _ = build_moisture_history(midnight)
    assert not midnight_history.loc[midnight_history["timestamp_utc"].eq(pd.Timestamp("2026-11-02T00:00:00Z")), "moisture_ready"].item()
    assert all(len(columns) == 4 for columns in features.values())
    return {"reference_state": reference.iloc[0].to_dict(), "checks": [
        "reference_values_and_units", "dry_air_and_invalid_humidity", "constant_moisture_warming",
        "pressure_effect_and_invalid_pressure", "future_changes_do_not_change_past_features",
        "history_resets_after_gap", "history_resets_at_utc_midnight",
    ]}


def metric_rows(rows):
    result = evaluate_rows(rows)
    for label, state in [(0, "empty"), (1, "occupied")]:
        predicted = rows["prediction"].eq(label)
        result[f"{state}_precision"] = float(rows.loc[predicted, "label"].eq(label).mean()) if predicted.any() else 0.0
    return result


def summary_plot(comparison, destination):
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for axis, (scenario, title) in zip(axes, [
        ("original", "Recorded labels only"), ("plus_recalled_locked", "+ recalled locked absence"),
        ("plus_all_likely", "+ all three inferred absences"),
    ]):
        rows = comparison[comparison["scenario"].eq(scenario)]
        positions = np.arange(len(rows))
        axis.bar(positions - 0.18, rows["empty_recall"] * 100, 0.36, label="Empty correctly recognized", color="#2563eb")
        axis.bar(positions + 0.18, rows["false_empty_fraction_when_occupied"] * 100, 0.36, label="Occupied incorrectly called empty", color="#dc2626")
        axis.set_xticks(positions, ["Previous", "+ pressure", "+ absolute\nhumidity", "+ humidity\nratio"], rotation=20, ha="right")
        axis.set_title(title, fontsize=11)
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Percent of readings within the stated true state")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    figure.suptitle("Moisture features: exploratory day-excluded comparison, not deployment accuracy", y=1.07, fontsize=12)
    figure.tight_layout()
    figure.savefig(destination / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)


def write_report(destination, comparison, per_day, composition, audit, reproduction):
    display = comparison[["scenario", "feature_set", "balanced_accuracy", "empty_recall", "occupied_recall", "empty_precision", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]].copy()
    percentage_columns = ["balanced_accuracy", "empty_recall", "occupied_recall", "empty_precision", "false_empty_fraction_when_occupied"]
    display[percentage_columns] = (display[percentage_columns] * 100).round(1)
    display["feature_set"] = display["feature_set"].map(FEATURE_TITLES)
    document = ["""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Occupancy moisture comparison</title>
<style>body{font:15px/1.6 system-ui;margin:28px;color:#172235;max-width:1600px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #d5dce5;padding:7px}.scroll{overflow:auto}.notice{background:#fff4d6;padding:15px}img{max-width:100%}h2{margin-top:30px}</style></head><body>
<h1>Can moisture-derived features improve occupancy estimates for 0036?</h1>
<p class="notice">Exploratory comparison on previously inspected days, NOT a new independent final test. No model is deployed. Original data, labels and models are unchanged. No background model, HMM, firmware or dashboard change is included.</p>
<h2>What changed?</h2><p>The classifier remains balanced logistic regression with the same eight excluded-day folds and fixed 0.5 threshold. The reference uses 26 existing sensor-change features. Each added quantity contributes its current value, deviation from its trailing one/five-minute mean, and five-minute variability. Pressure alone is a control because humidity ratio needs pressure; absolute humidity does not.</p>
<p>Absolute humidity estimates grams of water vapor per cubic meter. Humidity ratio estimates grams of water vapor per kilogram of dry air. They are calculated separately from each sensor's own temperature/humidity pair. They are not independent sensors, and can clarify a nonlinear relationship without proving occupancy. No occupied/empty label is inferred from temperature itself.</p>
<p>Histories include current/past readings only, reset at UTC day boundaries, invalid data or gaps over 45 seconds, and require five minutes of continuous context. Features are computed before selecting labeled rows, so early labeled rows retain their real preceding history. Five-minute context is not automatically five-minute event detection.</p>
<h2>How to read the results</h2><p>Blue bars: proportion of truly empty labeled readings recognized as empty (higher is better). Red bars: proportion of truly occupied labeled readings incorrectly called empty (lower is better). Their denominators differ. Balanced accuracy averages empty and occupied recall; empty precision tells how often a predicted empty state is correct within this labeled subset. It is not a full-day reliability estimate. False-empty runs require three consecutive readings, about one minute; these are wrong-state runs, not necessarily independently triggered alerts.</p>
<img src="comparison.png" alt="Empty recognition versus false-empty errors for each label scenario">
<p>All five class-performance columns below are percentages. Runs per hour are rates, not percentages. Different label scenarios change which empty examples are evaluated, not only training. The original, recalled-locked and less-certain assumptions remain separate.</p><div class="scroll">"""]
    document.append(display.to_html(index=False, float_format=lambda value: f"{value:.3f}"))
    for title, table in [("Label composition", composition), ("Per-day results (fractions, not percentages)", per_day),
                         ("Derived-feature validity and ranges", audit), ("Reproduction of previous baseline", reproduction)]:
        document.extend([f"</div><h2>{html.escape(title)}</h2><div class='scroll'>", table.round(5).to_html(index=False)])
    document.append("</div><h2>Limits and next decision</h2><p>Few empty-room dates, correlated rows, uncertain inferred absences and uncontrolled HVAC limit interpretation. Whole-day exclusion prevents sharing a day between fitting and validation, but is not a chronological deployment test. Inspect day/interval results rather than selecting whichever pooled score looks best. Improvements must survive new independent sessions. Sensor bias/rounding still affects calculated moisture. A moisture feature cannot identify the cause of extra water vapor.</p><p>Background adjustment remains a separate future comparison. No unrecorded hours were relabeled empty. Door-state classification is not tested here.</p><h2>Formula sources</h2><ul>")
    document.extend(f"<li><a href='{html.escape(url)}'>{html.escape(name)}</a></li>" for name, url in SOURCES.items())
    document.append("</ul></body></html>")
    (destination / "index.html").write_text("".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Bounded humidity-feature occupancy comparison for board 0036.")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--check-only", action="store_true", help="Run synthetic formula and causality checks without creating outputs.")
    arguments = parser.parse_args()
    checks = numerical_checks()
    if arguments.check_only:
        print(json.dumps(checks, indent=2))
        return
    if not re.fullmatch(r"v[1-9][0-9]*", arguments.version):
        parser.error("Version must be v1, v2, etc.")
    destination = ROOT / "models" / f"occupancy_moisture_{arguments.version}"
    if destination.exists():
        parser.error("Results already exist; choose a new version, never overwrite them.")
    parent = ROOT / "models/occupancy_sensitivity_v2"
    labels = ROOT / "data/events/prepared_v1"
    revised_labels = ROOT / "data/events/occupancy_revision_v2"
    protected = {path: checksum(path) for directory in [parent, labels, revised_labels] for path in directory.iterdir() if path.is_file()}
    protocol = json.loads((parent / "protocol.json").read_text(encoding="utf-8"))
    for directory in [parent, revised_labels]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["outputs"].items():
            if checksum(directory / name) != expected:
                raise ValueError(f"Parent checksum mismatch: {directory.name}/{name}")
    print("Loading frozen sources and reproducing the existing feature/label definitions...", flush=True)
    frame, original_features, intervals, events, label_manifest, invalid_count = make_features(labels)
    frame, previous_features = add_change_features(frame, original_features["current_and_history"])
    revised, frame = revised_intervals(intervals, events, frame)
    saved_intervals = pd.read_csv(revised_labels / "intervals.csv", keep_default_na=False)
    key_columns = ["interval_id", "start_utc", "end_utc_exclusive", "occupancy_state", "label_evidence", "occupancy_candidate"]
    pd.testing.assert_frame_equal(revised[key_columns].astype(str), saved_intervals[key_columns].astype(str))
    _, raw, _, _ = load_inputs(labels)
    protected.update({ROOT / source["csv"]: source["sha256"] for source in label_manifest["reading_sources"]})
    moisture, moisture_features, moisture_invalid = build_moisture_history(raw)
    frame = frame.merge(moisture, on="timestamp_utc", how="left", validate="one_to_one")
    added = [column for columns in moisture_features.values() for column in columns]
    eligible = frame[added].notna().all(axis=1) & frame["moisture_ready"].eq(True)
    labeled = frame[frame["label"].notna()]
    excluded = labeled.loc[~eligible.loc[labeled.index], ["timestamp_utc", "day", "label", "evidence", "interval"]].copy()
    feature_sets = {
        "changes": previous_features["changes"],
        "changes_plus_pressure": previous_features["changes"] + moisture_features["PRESS"],
        "changes_plus_absolute_humidity": previous_features["changes"] + moisture_features["BME_AH"] + moisture_features["SEN_AH"],
        "changes_plus_humidity_ratio": previous_features["changes"] + moisture_features["BME_W"] + moisture_features["SEN_W"],
    }
    if len(set(day for fold in protocol["folds"] for day in fold)) != sum(map(len, protocol["folds"])):
        raise ValueError("Parent folds contain repeated days.")
    if set(labeled["day"]) != {day for fold in protocol["folds"] for day in fold}:
        raise ValueError("Labeled-day inventory differs from the frozen folds.")
    destination.mkdir(parents=True, exist_ok=False)
    study_protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036",
        "purpose": "fixed_moisture_feature_ablation_not_independent_final_test", "all_days_previously_inspected": True,
        "model": "logistic_regression", "class_weight": "balanced", "C": 1.0, "seed": 42,
        "threshold": 0.5, "folds": protocol["folds"], "scenarios": {name: sorted(evidence) for name, evidence in SCENARIOS.items()},
        "features": feature_sets, "sources": SOURCES,
        "formulas": {"vapor_hpa": "RH/100 * 6.112 * exp(17.62*T_C/(243.12+T_C))",
                     "absolute_g_m3": "216.7 * vapor_hpa / (273.15 + T_C)",
                     "humidity_ratio_g_kg_dry_air": "621.99 * vapor_hpa / (PRESS_hpa - vapor_hpa)"},
        "pressure_range_hpa": [300, 1100], "formula_note": "Magnus approximation over water; no extra metrological calibration or uncertainty claim.",
        "history": "Past/current only, no interpolation, reset UTC day/gap>45s/invalid packet, full five-minute context, rolling includes current.",
        "cohort": "Identical valid rows for all candidates within a scenario; parent baseline also reproduced on its full original cohort.",
        "parent_protocol_sha256": checksum(parent / "protocol.json"), "label_manifest_sha256": checksum(labels / "manifest.json"),
        "reading_sources": label_manifest["reading_sources"], "invalid_base_sensor_rows": invalid_count,
        "invalid_rows_with_pressure_and_moisture": moisture_invalid, "excluded_labeled_rows": len(excluded),
        "models_deployed": False, "background_adjustment": False, "sklearn_version": sklearn.__version__,
        "script_sha256": checksum(Path(__file__)),
        "dependencies": {name: checksum(ROOT / name) for name in ["compare_occupancy_revisions.py", "train_experiment_models.py", "plot_experiment_events.py", "prepare_experiment_labels.py", "download_experiment_data.py"]},
    }
    (destination / "protocol.json").write_text(json.dumps(study_protocol, indent=2), encoding="utf-8")
    excluded.to_csv(destination / "excluded_labeled_rows.csv", index=False)
    labeled[eligible.loc[labeled.index]].to_csv(destination / "labeled_features.csv.gz", index=False)
    checks.update({"baseline_reproduction": [], "no_protected_sources_changed": False})
    previous_results = pd.read_csv(parent / "comparison.csv")
    comparisons, daily, contexts, interval_rows, transitions, predictions, fold_counts, composition, reproduction = [], [], [], [], [], [], [], [], []
    with threadpool_limits(limits=2):
        for scenario, evidence in SCENARIOS.items():
            full = labeled[labeled["evidence"].isin(evidence)]
            data = full[eligible.loc[full.index]]
            for (label, level), group in data.groupby(["label", "evidence"]):
                composition.append({"scenario": scenario, "state": "occupied" if label else "empty", "evidence": level,
                                    "rows": len(group), "minutes_at_30sec": len(group) / 2, "days": group["day"].nunique(), "intervals": group["interval"].nunique()})
            for feature_set, columns in feature_sets.items():
                pieces, full_reference = [], []
                for fold_number, validation_days in enumerate(protocol["folds"]):
                    training, validation = data[~data["day"].isin(validation_days)], data[data["day"].isin(validation_days)]
                    if training["label"].nunique() != 2 or not set(training["day"]).isdisjoint(validation["day"]):
                        raise ValueError("Invalid training classes or day exclusion.")
                    model = fit_pipeline("logistic_regression", training[columns], training["label"].astype(int))
                    piece = validation[["timestamp_utc", "SEQ", "day", "label", "interval", "evidence", "door_context"]].copy()
                    piece["prediction"] = model.predict(validation[columns])
                    piece["occupied_score_uncalibrated"] = model.predict_proba(validation[columns])[:, 1]
                    piece["fold"] = fold_number
                    pieces.append(piece)
                    fold_counts.append({"scenario": scenario, "feature_set": feature_set, "fold": fold_number,
                                        "validation_days": ";".join(validation_days), "training_rows": len(training),
                                        "training_empty_rows": int(training["label"].eq(0).sum()), "validation_rows": len(validation)})
                    if feature_set == "changes":
                        reference_training = full[~full["day"].isin(validation_days)]
                        reference_validation = full[full["day"].isin(validation_days)]
                        if len(reference_training) == len(training) and len(reference_validation) == len(validation):
                            full_reference.append(piece)
                        else:
                            reference_model = fit_pipeline("logistic_regression", reference_training[columns], reference_training["label"].astype(int))
                            reference_piece = reference_validation[["timestamp_utc", "day", "label"]].copy()
                            reference_piece["prediction"] = reference_model.predict(reference_validation[columns])
                            full_reference.append(reference_piece)
                rows = pd.concat(pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
                if len(rows) != len(data) or not rows["timestamp_utc"].is_unique:
                    raise ValueError("Missing or duplicate excluded-day predictions.")
                identity = {"scenario": scenario, "feature_set": feature_set, "model": "logistic_regression", "feature_count": len(columns)}
                result = {**identity, **metric_rows(rows)}
                comparisons.append(result)
                for day, group in rows.groupby("day"):
                    daily.append({**identity, "day": day, **metric_rows(group)})
                for door, group in rows.groupby("door_context"):
                    contexts.append({**identity, "door_context": door, **metric_rows(group)})
                for interval, group in rows.groupby("interval"):
                    interval_rows.append({**identity, "interval": interval, "day": group["day"].iloc[0],
                                          "evidence": group["evidence"].iloc[0], "true_state": "occupied" if group["label"].iloc[0] else "empty",
                                          "rows": len(group), "correct_fraction": float(group["prediction"].eq(group["label"]).mean())})
                transitions.extend({**identity, **event} for event in transition_results(rows, events))
                for name, value in identity.items():
                    rows[name] = value
                predictions.append(rows)
                if feature_set == "changes":
                    reference = pd.concat(full_reference, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
                    expected = previous_results[previous_results["scenario"].eq(scenario) & previous_results["model"].eq("logistic_regression") & previous_results["feature_set"].eq("changes")].iloc[0]
                    for metric, actual in evaluate_rows(reference).items():
                        if not np.isclose(actual, expected[metric], atol=1e-10, equal_nan=True):
                            raise ValueError(f"Previous baseline not reproduced: {scenario}/{metric}")
                    reproduction.append({"scenario": scenario, "status": "all_previous_metrics_reproduced", "rows": len(reference), "common_cohort_rows": len(data)})
                    checks["baseline_reproduction"].append(scenario)
                print(f"{scenario}/{feature_set}: empty recall={result['empty_recall']:.3f}; false-empty={result['false_empty_fraction_when_occupied']:.3f}; balanced={result['balanced_accuracy']:.3f}", flush=True)
    comparison = pd.DataFrame(comparisons)
    for name, records in [("comparison.csv", comparison), ("per_day.csv", daily), ("door_context.csv", contexts),
                          ("per_interval.csv", interval_rows), ("event_response.csv", transitions), ("fold_counts.csv", fold_counts),
                          ("label_composition.csv", composition), ("baseline_reproduction.csv", reproduction)]:
        pd.DataFrame(records).to_csv(destination / name, index=False)
    pd.concat(predictions, ignore_index=True).to_csv(destination / "out_of_fold_predictions.csv.gz", index=False)
    baseline = comparison[comparison["feature_set"].eq("changes")].set_index("scenario")
    deltas = comparison.copy()
    for metric in ["balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]:
        deltas[f"{metric}__difference_from_previous"] = deltas[metric] - deltas["scenario"].map(baseline[metric])
    deltas.to_csv(destination / "paired_differences.csv", index=False)
    audit = []
    for column in ["PRESS__current", *[f"{metric}__current" for metric in MOISTURE_METRICS]]:
        values = moisture.loc[moisture["moisture_ready"], column]
        audit.append({"metric": column, "valid_rows": int(values.count()), "min": values.min(), "median": values.median(), "max": values.max()})
    pd.DataFrame(audit).to_csv(destination / "derived_feature_audit.csv", index=False)
    summary_plot(comparison, destination)
    write_report(destination, comparison, pd.DataFrame(daily), pd.DataFrame(composition), pd.DataFrame(audit), pd.DataFrame(reproduction))
    for path, expected in protected.items():
        if checksum(path) != expected:
            raise ValueError(f"Protected source changed: {path}")
    checks["no_protected_sources_changed"] = True
    (destination / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
                "outputs": {path.name: checksum(path) for path in destination.iterdir() if path.is_file()}}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
