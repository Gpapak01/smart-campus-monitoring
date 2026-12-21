import json

import numpy as np
import pandas as pd

from compare_pressure_reassessment import DESTINATION, read_frame
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum
from pressure_reassessment_features import build_pressure_history


def binary_metrics(truth, predicted):
    state0 = truth == 0
    state1 = truth == 1
    recall0 = float(np.mean(predicted[state0] == 0)) if state0.any() else np.nan
    recall1 = float(np.mean(predicted[state1] == 1)) if state1.any() else np.nan
    return {"accuracy": float(np.mean(truth == predicted)), "balanced_accuracy": (recall0 + recall1) / 2,
            "recall0": recall0, "recall1": recall1}


def validate_task(task, protocol):
    directory = DESTINATION / task
    predictions = read_frame(directory / "predictions.csv.gz")
    specifications = protocol[task + "_candidates"]
    group = "scenario" if task == "occupancy" else "cohort"
    truth = "label" if task == "occupancy" else "door_label"
    expected_counts = protocol[task + "_eligibility"]["original_rows"]
    if set(predictions.candidate) != set(specifications) or predictions.duplicated(["candidate", group, "timestamp_utc"]).any():
        raise ValueError("Missing candidate or duplicate predictions.")
    comparisons = pd.read_csv(directory / "comparison.csv")
    if task == "door":
        comparisons = comparisons[comparisons.scope.eq("all_known")]
    count = 0
    for (name, cohort), rows in predictions.groupby(["candidate", group]):
        original = comparisons[comparisons.candidate.eq(name) & comparisons[group].eq(cohort)].iloc[0]
        metrics = binary_metrics(rows[truth].to_numpy(dtype=int), rows.prediction.to_numpy(dtype=int))
        first, second = ("empty_recall", "occupied_recall") if task == "occupancy" else ("closed_recall", "open_recall")
        for key in ["accuracy", "balanced_accuracy"]:
            np.testing.assert_allclose(original[key], metrics[key], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose([original[first], original[second]], [metrics["recall0"], metrics["recall1"]], atol=1e-12)
        count += 1
    for name, rows in predictions.groupby("candidate"):
        if task == "door":
            assert len(rows) == expected_counts
        else:
            assert rows.groupby("scenario").size().to_dict() == {"original": 7158, "plus_recalled_locked": 7270, "plus_all_likely": 7510}
    partitions = protocol[task + "_partitions"]
    for partition in partitions:
        train_key = "outer_training_days" if task == "occupancy" else "training_days"
        valid_key = "outer_validation_days" if task == "occupancy" else "validation_days"
        assert not set(partition[train_key]) & set(partition[valid_key])
        fold = partition["outer_fold"] if task == "occupancy" else partition["fold"]
        selected = predictions[predictions.fold.eq(fold)]
        if task == "occupancy":
            selected = selected[selected.scenario.eq(partition["scenario"])]
        assert set(selected.day) == set(partition[valid_key])
    for name, spec in specifications.items():
        if spec["reference"]:
            old = specifications[spec["reference"]]
            assert spec["columns"][:len(old["columns"])] == old["columns"]
            assert all("PRESS__" in column for column in spec["columns"][len(old["columns"]):])
    daily = pd.read_csv(directory / "per_day.csv")
    day_groups = predictions.groupby(["candidate", group, "day"], sort=False)
    for _, row in daily.iterrows():
        selected = day_groups.get_group((row.candidate, row[group], row.day))
        metrics = binary_metrics(selected[truth].to_numpy(dtype=int), selected.prediction.to_numpy(dtype=int))
        np.testing.assert_allclose(row.balanced_accuracy, metrics["balanced_accuracy"], atol=1e-12, equal_nan=True)
    return {"pooled_metric_rows_recomputed": count, "per_day_rows_recomputed": len(daily), "prediction_rows": len(predictions)}


def validate_manual_pressure():
    _, raw, _, _ = load_inputs(ROOT / "data/events/prepared_v1")
    rebuilt, corrected_audit = build_pressure_history(raw)
    rebuilt = rebuilt.set_index("timestamp_utc")
    raw = raw.set_index("timestamp_utc")
    checks = 0
    labelled_values_verified = 0
    for task in ["door", "occupancy"]:
        features = read_frame(DESTINATION / task / "labeled_features.csv.gz").set_index("timestamp_utc")
        columns = [column for column in rebuilt if "PRESS__" in column]
        np.testing.assert_allclose(features[columns], rebuilt.loc[features.index, columns], atol=1e-9, rtol=1e-9)
        labelled_values_verified += len(features) * len(columns)
        for position in np.linspace(0, len(features) - 1, 24).astype(int):
            point = features.iloc[position]
            timestamp = features.index[position]
            for minutes in [1, 5, 10, 15]:
                window = raw.loc[(raw.index > timestamp - pd.Timedelta(minutes=minutes)) & (raw.index <= timestamp), "PRESS"]
                np.testing.assert_allclose(point[f"PRESS__minus_mean_{minutes}min"], raw.loc[timestamp, "PRESS"] - window.mean(), atol=1e-9)
                np.testing.assert_allclose(point[f"PRESS__std_{minutes}min"], window.std(ddof=1), atol=1e-7, rtol=1e-7)
                checks += 2
            for minutes in [5, 10, 15]:
                target = timestamp - pd.Timedelta(minutes=minutes)
                previous = raw.loc[raw.index <= target].iloc[-1]
                np.testing.assert_allclose(point[f"long__PRESS__delta_{minutes}min"], raw.loc[timestamp, "PRESS"] - previous.PRESS, atol=1e-9)
                checks += 1
    return {"manual_numeric_checks": checks, "labelled_pressure_feature_values_rebuilt": labelled_values_verified,
            "corrected_raw_validity_audit": corrected_audit,
            "guard_hardening": "Converted nullable source measurements to ordinary floats before validity tests. Three unlabelled raw BME_T missing packets are now explicitly counted and reset. All saved labelled pressure features remain numerically identical; no refit/result change needed.",
            "current_feature_builder_sha256": checksum(ROOT / "pressure_reassessment_features.py")}


def main():
    output = DESTINATION / "independent_validation.json"
    if output.exists():
        raise FileExistsError("Existing validation is preserved.")
    manifest = json.loads((DESTINATION / "manifest.json").read_text())
    for relative, expected in manifest["outputs"].items():
        if checksum(DESTINATION / relative) != expected:
            raise ValueError(relative)
    protocol = json.loads((DESTINATION / "protocol_before_fitting.json").read_text())
    checks = {task: validate_task(task, protocol) for task in ["door", "occupancy"]}
    checks["pressure_feature_rebuild"] = validate_manual_pressure()
    checks["classification_metrics_independently_recomputed"] = True
    checks["frozen_date_partitions_and_pressure_only_additions_verified"] = True
    checks["models_deployed"] = False
    output.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


def finish_diagnostic_checks():
    directory = DESTINATION / "door_representation_diagnostic"
    output = directory / "independent_validation.json"
    if output.exists():
        raise FileExistsError("Existing diagnostic validation is preserved.")
    predictions = read_frame(directory / "predictions.csv.gz")
    comparisons = pd.read_csv(directory / "comparison.csv").query("scope == 'all_known'")
    count = 0
    grouped = predictions.groupby(["candidate", "cohort"])
    for _, row in comparisons.iterrows():
        selected = grouped.get_group((row.candidate, row.cohort))
        metrics = binary_metrics(selected.door_label.to_numpy(dtype=int), selected.prediction.to_numpy(dtype=int))
        np.testing.assert_allclose(row.balanced_accuracy, metrics["balanced_accuracy"], atol=1e-12)
        count += 1
    protocol = json.loads((DESTINATION / "protocol_before_fitting.json").read_text())
    intentionally_hardened = {"pressure_reassessment_features.py", "test_pressure_reassessment.py"}
    checked = 0
    for name, expected in protocol["protected_sha256"].items():
        if name not in intentionally_hardened:
            if checksum(ROOT / name) != expected:
                raise ValueError(f"Protected source unexpectedly changed: {name}")
            checked += 1
    result = {"diagnostic_metric_rows_recomputed": count, "protected_files_reverified": checked,
              "new_tooling_guard_fix": sorted(intentionally_hardened), "labelled_features_unchanged_after_fix": True,
              "models_deployed": False}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def draw_representation_diagnostic():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = DESTINATION / "door_representation_diagnostic"
    target = directory / "pressure_representation.png"
    if target.exists():
        raise FileExistsError("Existing figure is preserved.")
    comparison = pd.read_csv(directory / "comparison.csv").query("scope == 'all_known'")
    bases = ["all_original_history_5min", "all_original_combined_5min", "gas_thermal", "gas_particles"]
    variants = ["", "__pressure_current_only", "__pressure_changes_only", "__plus_pressure"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, cohort in zip(axes, comparison.cohort.unique()):
        lookup = comparison[comparison.cohort.eq(cohort)].set_index("candidate").balanced_accuracy
        values = np.array([[lookup[base + variant] * 100 for variant in variants] for base in bases])
        picture = axis.imshow(values, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        axis.set_xticks(range(4), ["Without\npressure", "+ pressure\nlevel only", "+ pressure\nchanges only", "+ full pressure\nhistory"])
        axis.set_yticks(range(4), ["Original8:5min history", "Original8:5min combined", "Gas + T/H:extended", "Gas + PM2.5/10:extended"])
        axis.set_title("Development dates" if cohort.startswith("development") else "Four old benchmark dates")
        for row in range(4):
            for column in range(4):
                axis.text(column, row, f"{values[row, column]:.1f}%", ha="center", va="center", color="black")
    figure.suptitle("Door pressure diagnostic: balanced accuracy, repeatedly inspected dates")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(target, dpi=140)
    plt.close(figure)


def final_manifest():
    output = DESTINATION / "final_manifest.json"
    if output.exists():
        raise FileExistsError("Existing final manifest is preserved.")
    result = {"status": "complete_with_independent_validation_and_representation_diagnostic", "models_deployed": False,
              "total_classifier_fits": 2248, "main_configurations": {"door": 50, "occupancy": 84},
              "additional_post_screening_door_configurations": 8,
              "current_script_hashes": {name: checksum(ROOT / name) for name in ["compare_pressure_reassessment.py",
                  "pressure_reassessment_features.py", "test_pressure_reassessment.py", "verify_pressure_reassessment.py",
                  "diagnose_pressure_representation.py"]},
              "outputs": {path.relative_to(DESTINATION).as_posix(): checksum(path) for path in DESTINATION.rglob("*") if path.is_file()}}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Final manifest:", output)


if __name__ == "__main__":
    main()
