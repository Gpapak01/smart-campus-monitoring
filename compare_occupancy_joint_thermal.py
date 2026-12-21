import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_occupancy_history import METADATA, ensure_new_destination, predict_fold, verify_unchanged
from compare_occupancy_particle_additions import foundation_comparisons
from compare_occupancy_revisions import SCENARIOS
from compare_occupancy_sensor_groups import summarize_predictions
from prepare_experiment_labels import ROOT, checksum


PARENT = ROOT / "models/occupancy_particle_additions_v1"
GROUP_SOURCE = ROOT / "models/occupancy_sensor_groups_v1"
DESTINATION = ROOT / "models/occupancy_joint_thermal_v1"
TARGET = "15min__pm1__plus_temperature_humidity"
REFERENCES = ["15min__pm1", "15min__pm1__plus_temperature", "15min__without_gas"]
ARCHIVED = "15min__all"
TITLES = ["PM1", "PM1 + temperature", "PM1 + temperature + humidity (new)",
          "PM2.5 + PM10 + temperature + humidity", "All eight measurements (archived)"]


def build_specifications(parent_candidates, group_candidates):
    specifications = {name: dict(parent_candidates[name]) for name in REFERENCES[:2]}
    specifications[REFERENCES[2]] = dict(group_candidates[REFERENCES[2]])
    thermal = specifications[REFERENCES[1]]
    humidity = parent_candidates["15min__pm1__plus_humidity"]
    existing = parent_candidates["15min__pm1"]["columns"]
    humidity_columns = [column for column in humidity["columns"] if column not in existing]
    columns = [*thermal["columns"], *humidity_columns]
    if len(humidity_columns) != 15 or len(columns) != 37 or len(set(columns)) != 37:
        raise ValueError("Exactly fifteen existing humidity inputs must be appended to the 22-input PM1+temperature reference.")
    if any(column.split("__")[0] not in {"PM1", "BME_T", "SEN_T", "BME_H", "SEN_H"}
           and column not in {"SEN_minus_BME_T", "SEN_minus_BME_H"} for column in columns):
        raise ValueError("Only PM1 and existing temperature/humidity features are permitted.")
    specifications[TARGET] = {"history": "15min", "sensor_set": "pm1__plus_temperature_humidity",
        "measurements": ["PM1", "BME_T", "SEN_T", "BME_H", "SEN_H"], "columns": columns, "feature_count": len(columns)}
    if len(specifications) != 4 or any(spec["history"] != "15min" for spec in specifications.values()):
        raise ValueError("One new extended configuration plus exactly three extended refitted controls are permitted.")
    return specifications


def verified_protocol(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("independent_validation_passed"):
        raise ValueError(f"Earlier comparison must be independently verified: {directory.name}")
    for name, digest in manifest["outputs"].items():
        if checksum(directory / name) != digest:
            raise ValueError(f"Earlier output changed: {directory.name}/{name}")
    return json.loads((directory / "protocol.json").read_text(encoding="utf-8"))


def load_frozen():
    parent, groups = verified_protocol(PARENT), verified_protocol(GROUP_SOURCE)
    for key in ["model", "folds", "fold_partitions", "scenarios", "reading_sources", "raw_unique_readings"]:
        if parent[key] != groups[key]:
            raise ValueError(f"Archived joint reference has different {key}.")
    protected = dict(parent["source_hashes"])
    protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in PARENT.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_occupancy_joint_thermal.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    data = pd.read_csv(PARENT / "labeled_features.csv.gz", low_memory=False, float_precision="round_trip")
    data.timestamp_utc = pd.to_datetime(data.timestamp_utc, format="mixed", utc=True)
    if len(data) != 7510 or data.timestamp_utc.duplicated().any():
        raise ValueError("All 7510 frozen unique labelled timestamps must remain.")
    specifications = build_specifications(parent["candidates"], groups["candidates"])
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    if not np.isfinite(data[columns].to_numpy(dtype=float)).all():
        raise ValueError("No new missing feature or candidate-dependent row exclusion is allowed.")
    if parent["scenarios"] != {name: sorted(evidence) for name, evidence in SCENARIOS.items()}:
        raise ValueError("The three label-evidence scenarios must remain separate and unchanged.")
    events = pd.read_csv(ROOT / "data/events/prepared_v1/event_audit.csv", dtype="string", keep_default_na=False)
    previous = {}
    for directory, names in [(PARENT, REFERENCES[:2] + [ARCHIVED]), (GROUP_SOURCE, REFERENCES[2:])]:
        frame = pd.read_csv(directory / "out_of_fold_predictions.csv.gz", float_precision="round_trip")
        frame.timestamp_utc = pd.to_datetime(frame.timestamp_utc, format="mixed", utc=True)
        for name in names:
            previous[name] = frame[frame.candidate.eq(name)].copy()
    return data, events, parent, groups, specifications, previous, protected


def verify_references(predictions, previous):
    count = 0
    keys = [*METADATA, "scenario", "fold", "prediction"]
    for name in REFERENCES:
        current = predictions[predictions.candidate.eq(name)].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        original = previous[name].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(current[keys], original[keys], check_dtype=False)
        np.testing.assert_allclose(current.occupied_score_uncalibrated, original.occupied_score_uncalibrated, rtol=1e-12, atol=1e-12)
        count += len(current)
    return count


def target_comparisons(predictions, comparison):
    differences, corrections = [], []
    for reference in REFERENCES:
        delta, corrected = foundation_comparisons(predictions, comparison, {TARGET: {"foundation": reference}})
        differences.append(delta)
        corrections.append(corrected)
    return pd.concat(differences, ignore_index=True), pd.concat(corrections, ignore_index=True)


def write_report(tables, destination):
    order = [REFERENCES[0], REFERENCES[1], TARGET, REFERENCES[2], ARCHIVED]
    scenarios = ["original", "plus_recalled_locked", "plus_all_likely"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, (metric, title, palette) in zip(axes, [("balanced_accuracy", "Balanced accuracy: higher is better", "viridis"),
            ("false_empty_fraction_when_occupied", "Occupied wrongly called empty: lower is better", "viridis_r")]):
        matrix = tables["comparison"].pivot(index="candidate", columns="scenario", values=metric).reindex(index=order, columns=scenarios) * 100
        picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap=palette, aspect="auto")
        axis.set_xticks(range(3), ["Original", "+ recalled", "+ all likely"])
        axis.set_yticks(range(5), TITLES, fontsize=9)
        axis.set_title(title, fontsize=10)
        for row in range(5):
            for column in range(3):
                value = matrix.iloc[row, column]
                background = picture.cmap(picture.norm(value))
                luminance = sum(weight * component for weight, component in zip([0.2126, 0.7152, 0.0722], background[:3]))
                axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="black" if luminance > 0.5 else "white")
        figure.colorbar(picture, ax=axis, shrink=0.8)
    figure.suptitle("Occupancy joint thermal check: all extended histories, repeatedly inspected dates", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(destination / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Occupancy joint thermal check</title>",
        "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style></head><body>",
        "<h1>One fixed new configuration: extended PM1 + temperature + humidity</h1>",
        "<p>Board0036 only. Append the existing BME/SEN humidity features and contrast to PM1+temperature. Reproduce PM1, PM1+temperature and the earlier PM2.5+PM10+temperature+humidity reference. All use the same extended features, balanced logistic classifier, labels, eight excluded-day folds and threshold. The full-input control is archived, not refitted.</p>",
        "<p>This is one new representation plus three refitted controls: no new sensor/transform, time/background/family/threshold/smoothing/ensemble search. No inner selection or nested selector is needed for one fixed new question. No final estimator is deployed. Five-minute candidates remain archived, not deleted or silently replaced.</p>",
        "<p>All dates repeatedly inspected: exploratory, not independent prospective/chronological/cross-room validation. Each evidence scenario has different labels and refitted classifiers, not a frozen model tested on additional periods. Unknown nights remain unlabelled. Scores are uncalibrated. CSV/HTML rates are fractions; the chart uses percentages. Longer context means readiness after startup/reset, not a mandatory fifteen-minute delay after actions.</p>",
        "<img src='comparison.png' alt='All evidence scenarios for the new joint condition and matched extended references'>"]
    for title, table in [("All state results", tables["comparison"]), ("New condition against each refitted reference", tables["target_differences"]),
                         ("Corrections and introduced errors", tables["target_corrections"]), ("Equal-day consistency", tables["equal_day_summary"]),
                         ("Action confirmations", tables["event_summary"]), ("Per-day results", tables["per_day"])]:
        document.extend([f"<h2>{title}</h2><div class='scroll'>", table.round(5).to_html(index=False), "</div>"])
    document.append("<p>See README.md for interpretation, retained trade-offs and limits. No next model comparison follows automatically.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="One fixed extended PM1+temperature+humidity check with three reproduced references.")
    parser.add_argument("--check-only", action="store_true", help="Verify frozen inputs and partitions without fitting or writing.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    data, events, parent, groups, specifications, previous, protected = load_frozen()
    for partition in parent["fold_partitions"]:
        rows = data[data.evidence.isin(SCENARIOS[partition["scenario"]])]
        training = rows[rows.day.isin(partition["outer_training_days"])]
        validation = rows[rows.day.isin(partition["outer_validation_days"])]
        if len(training) != partition["training_rows"] or len(validation) != partition["validation_rows"] or set(training.day) & set(validation.day):
            raise ValueError("Original grouped-day training/validation rows changed.")
    print(f"Validated one new37-input condition, three controls, 7510 common rows and {len(protected)} protected files.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy_empty_or_occupied",
        "new_candidate": TARGET, "refitted_controls": REFERENCES, "archived_control": ARCHIVED, "candidates": specifications,
        "fitted_configurations": 4, "new_configurations": 1, "model": parent["model"], "scenarios": parent["scenarios"],
        "folds": parent["folds"], "fold_partitions": parent["fold_partitions"], "primary_scenario": "original",
        "raw_unique_readings": parent["raw_unique_readings"], "reading_sources": parent["reading_sources"],
        "labelled_union_rows": len(data), "excluded_labelled_rows": 0,
        "features": "Keep the22 PM1+temperature inputs unchanged in order and append the15 existing humidity inputs, including SEN-minus-BME humidity. Extended history only, same causal windows/shared validity; no new transformation.",
        "selection": "None: one fixed new candidate, three reproduced references. No inner fits, nested selector, grid, pair weighting or decision tuning.",
        "scope_limit": "No five-minute new candidate or deletion of archived histories; no gas, additional particle sets, clock, learned background, new family, hyperparameter, threshold, smoothing, ensemble or deployment.",
        "limitation": "Repeatedly inspected exploratory date folds, not independent prospective/chronological/cross-room validation. Few independently confirmed absences; evidence scenarios change ground truth and refit the classifier.",
        "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    data[[*METADATA, *columns]].to_csv(DESTINATION / "labeled_features.csv.gz", index=False)
    predictions, fits = [], 0
    with threadpool_limits(limits=2):
        for partition in parent["fold_partitions"]:
            scenario, fold = partition["scenario"], partition["outer_fold"]
            rows = data[data.evidence.isin(SCENARIOS[scenario])]
            training = rows[rows.day.isin(partition["outer_training_days"])]
            validation = rows[rows.day.isin(partition["outer_validation_days"])]
            for candidate, spec in specifications.items():
                predicted = predict_fold(training, validation, spec["columns"])
                fits += 1
                predictions.append(predicted.assign(scenario=scenario, fold=fold, candidate=candidate, selected_source=candidate))
            print(f"Completed {scenario}, fold {fold + 1}/8.", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    reproduced = verify_references(predictions, previous)
    controls = previous[ARCHIVED].assign(selected_source="archived_full_input_control")
    predictions = pd.concat([predictions, controls], ignore_index=True)
    reporting = {**specifications, ARCHIVED: groups["candidates"][ARCHIVED]}
    tables = summarize_predictions(predictions, events, reporting)
    tables["target_differences"], tables["target_corrections"] = target_comparisons(predictions, tables["comparison"])
    predictions.to_csv(DESTINATION / "out_of_fold_predictions.csv.gz", index=False)
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    write_report(tables, DESTINATION)
    verify_unchanged(protected)
    checks = {"classifier_fits": fits, "new_configuration_fits": len(parent["fold_partitions"]), "inner_fits": 0,
        "outer_partitions": len(parent["fold_partitions"]), "refitted_reference_predictions_reproduced": reproduced,
        "training_only_scaler_checked": True, "same_labelled_rows": len(data), "excluded_rows": 0,
        "protected_files_unchanged": len(protected), "models_deployed": False}
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
        "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(tables["comparison"][["scenario", "candidate", "balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied"]].round(5).to_string(index=False), flush=True)
    print(f"Saved {DESTINATION.relative_to(ROOT)}; previous occupancy and all door results preserved.", flush=True)


if __name__ == "__main__":
    main()
