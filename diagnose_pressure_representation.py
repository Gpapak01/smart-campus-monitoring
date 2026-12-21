import json

import pandas as pd
from threadpoolctl import threadpool_limits

from compare_pressure_reassessment import DESTINATION, add_spec, compare_to_archive, door_tables, fit_door_candidate, paired_results, read_frame
from diagnose_door_model import pure_actions
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum
from pressure_reassessment_features import pressure_columns


DIRECTORY = DESTINATION / "door_representation_diagnostic"
FOUNDATIONS = ["all_original_history_5min", "all_original_combined_5min", "gas_thermal", "gas_particles"]


def main():
    if DIRECTORY.exists():
        raise FileExistsError("Existing diagnostic is preserved.")
    manifest = json.loads((DESTINATION / "manifest.json").read_text())
    for relative, expected in manifest["outputs"].items():
        if checksum(DESTINATION / relative) != expected:
            raise ValueError(relative)
    protocol = json.loads((DESTINATION / "protocol_before_fitting.json").read_text())
    data = read_frame(DESTINATION / "door/labeled_features.csv.gz")
    specs = {}
    for name in FOUNDATIONS:
        foundation = protocol["door_candidates"][name]
        for suffix, added in [("current_only", ["PRESS__current"]),
                              ("changes_only", pressure_columns(foundation["history"]))]:
            add_spec(specs, name + "__pressure_" + suffix, [*foundation["columns"], *added],
                     reference=name, history=foundation["history"])
    DIRECTORY.mkdir()
    description = {"purpose": "Post-screening representation diagnostic, not independent validation or a new selection procedure.",
        "foundations": FOUNDATIONS, "candidates": specs, "fits": len(specs) * len(protocol["door_partitions"]),
        "comparison": "For four existing foundations append only the absolute pressure level or only centered pressure-change/variability features. Compare against already verified foundation and full-pressure histories. No tuning or occupancy changes.",
        "chronology": "Declared after the134configuration screen was inspected. All dates already inspected; do not describe as preregistered or untouched confirmation.",
        "source_hashes": {name: checksum(DESTINATION / name) for name in ["protocol_before_fitting.json", "door/labeled_features.csv.gz", "door/predictions.csv.gz"]}}
    (DIRECTORY / "protocol_before_fitting.json").write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    pieces = []
    with threadpool_limits(limits=2):
        for partition in protocol["door_partitions"]:
            training = data[data.day.isin(partition["training_days"])]
            validation = data[data.day.isin(partition["validation_days"])]
            for name, spec in specs.items():
                predicted = fit_door_candidate(training, validation, spec)
                pieces.append(predicted.assign(candidate=name, cohort=partition["cohort"], fold=partition["fold"]))
    archived = read_frame(DESTINATION / "door/predictions.csv.gz")
    controls = [name for base in FOUNDATIONS for name in [base, base + "__plus_pressure"]]
    predictions = pd.concat([*pieces, archived[archived.candidate.isin(controls)]], ignore_index=True)
    reporting = {**{name: protocol["door_candidates"][name] for name in controls}, **specs}
    _, _, events, intervals = load_inputs(ROOT / "data/events/prepared_v1")
    intervals["door_candidate"] = intervals.door_candidate.eq("True")
    reports = door_tables(predictions, pure_actions(intervals, events))
    reports.update(paired_results(predictions, reporting, "door"))
    predictions.to_csv(DIRECTORY / "predictions.csv.gz", index=False)
    for name, frame in reports.items():
        frame.to_csv(DIRECTORY / f"{name}.csv", index=False)
    for name, expected in description["source_hashes"].items():
        if checksum(DESTINATION / name) != expected:
            raise ValueError("An earlier result changed.")
    (DIRECTORY / "checks.json").write_text(json.dumps({"fits": description["fits"], "new_configurations": len(specs),
        "earlier_results_unchanged": True, "models_deployed": False}, indent=2) + "\n", encoding="utf-8")
    print(reports["comparison"].query("scope == 'all_known'")[["candidate", "cohort", "balanced_accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()
