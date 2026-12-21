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
from compare_occupancy_revisions import SCENARIOS
from compare_occupancy_sensor_groups import GROUPS, NESTED, inner_day_folds, simple_scores, summarize_predictions
from prepare_experiment_labels import ROOT, checksum


PARENT = ROOT / "models/occupancy_particle_sets_v1"
HISTORY = ROOT / "models/occupancy_history_v1"
DESTINATION = ROOT / "models/occupancy_particle_additions_v1"
FOUNDATIONS = ["5min__pm25_pm10", "15min__pm25_pm10", "15min__pm1"]
ADDITIONS = {"none": [], **{name: GROUPS[name] for name in ["gas", "temperature", "humidity"]}}
FOUNDATION_TITLES = ["PM2.5 + PM10\n5 min", "PM2.5 + PM10\nextended", "PM1\nextended"]


def build_specifications(particle_candidates, history_features):
    specifications = {}
    for foundation in FOUNDATIONS:
        reference = particle_candidates[foundation]
        history_name = "changes_5min" if reference["history"] == "5min" else "changes_5min_plus_10_15min"
        for addition, measurements in ADDITIONS.items():
            contrasts = {"temperature": "SEN_minus_BME_T", "humidity": "SEN_minus_BME_H"}
            columns = list(reference["columns"])
            columns.extend(column for column in history_features[history_name]
                           if column.split("__")[0] in measurements or column == contrasts.get(addition))
            if len(columns) != len(set(columns)) or not columns:
                raise ValueError("Every candidate needs unique, explicitly retained inputs.")
            candidate = foundation if addition == "none" else f"{foundation}__plus_{addition}"
            specifications[candidate] = {"foundation": foundation, "addition": addition, "history": reference["history"],
                "sensor_set": reference["sensor_set"] if addition == "none" else f"{reference['sensor_set']}__plus_{addition}",
                "measurements": [*reference["measurements"], *measurements], "columns": columns, "feature_count": len(columns)}
    if len(specifications) != 12:
        raise ValueError("Only three foundations times four fixed addition conditions are permitted.")
    return specifications


def select_candidate(scores, specifications):
    if not {"candidate", "inner_fold", "balanced_accuracy"}.issubset(scores.columns):
        raise ValueError("Explicit candidate and inner-fold scores are required.")
    if len(specifications) != 12 or set(scores.candidate) != set(specifications) or set(scores.inner_fold) != {0, 1, 2}:
        raise ValueError("Only twelve fixed configurations in three inner folds are selectable.")
    if scores.duplicated(["candidate", "inner_fold"]).any() or not scores.groupby("candidate").size().eq(3).all():
        raise ValueError("Exactly one score per candidate and inner fold is required.")
    if not np.isfinite(scores.balanced_accuracy).all():
        raise ValueError("Inner scores must be finite.")
    ranking = scores.groupby("candidate").balanced_accuracy.mean().reset_index(name="mean_inner_balanced_accuracy")
    ranking["feature_count"] = ranking.candidate.map(lambda name: specifications[name]["feature_count"])
    ranking = ranking.sort_values(["mean_inner_balanced_accuracy", "feature_count", "candidate"],
                                 ascending=[False, True, True]).reset_index(drop=True)
    return ranking.candidate.iloc[0], ranking


def merge_frozen_features(history, particles):
    keys = METADATA
    if len(history) != 7510 or len(particles) != 7510 or history.timestamp_utc.duplicated().any() or particles.timestamp_utc.duplicated().any():
        raise ValueError("Both sources must retain all 7510 unique labelled timestamps.")
    matched = history.merge(particles, on=keys, suffixes=("", "_particle"), how="inner", validate="one_to_one")
    if len(matched) != len(history):
        raise ValueError("Label, evidence or interval metadata changed across feature sources.")
    for column in particles.columns:
        if column in history and column not in keys:
            np.testing.assert_array_equal(matched[column], matched[f"{column}_particle"], err_msg=column)
    additions = [column for column in particles.columns if column not in history]
    return history.merge(particles[[*keys, *additions]], on=keys, how="inner", validate="one_to_one")


def load_frozen():
    manifest = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("independent_validation_passed"):
        raise ValueError("The preceding particle comparison must be independently verified first.")
    for name, digest in manifest["outputs"].items():
        if checksum(PARENT / name) != digest:
            raise ValueError(f"Parent output changed: {name}")
    parent = json.loads((PARENT / "protocol.json").read_text(encoding="utf-8"))
    protected = dict(parent["source_hashes"])
    protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in PARENT.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_occupancy_particle_additions.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    history = pd.read_csv(HISTORY / "labeled_features.csv.gz", low_memory=False, float_precision="round_trip")
    particles = pd.read_csv(PARENT / "labeled_particle_features.csv.gz", low_memory=False, float_precision="round_trip")
    for frame in [history, particles]:
        frame.timestamp_utc = pd.to_datetime(frame.timestamp_utc, format="mixed", utc=True)
    data = merge_frozen_features(history, particles)
    if not data.eligible_15min.all():
        raise ValueError("Common fifteen-minute readiness must remain unchanged.")
    history_protocol = json.loads((HISTORY / "protocol.json").read_text(encoding="utf-8"))
    specifications = build_specifications(parent["candidates"], history_protocol["features"])
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    if not np.isfinite(data[columns].to_numpy(dtype=float)).all():
        raise ValueError("No candidate may silently impute new missing history or lose labelled rows.")
    if parent["scenarios"] != {name: sorted(evidence) for name, evidence in SCENARIOS.items()}:
        raise ValueError("Label-evidence scenarios must remain separate and unchanged.")
    events = pd.read_csv(ROOT / "data/events/prepared_v1/event_audit.csv", dtype="string", keep_default_na=False)
    previous = pd.read_csv(PARENT / "out_of_fold_predictions.csv.gz", float_precision="round_trip")
    previous.timestamp_utc = pd.to_datetime(previous.timestamp_utc, format="mixed", utc=True)
    return data, events, parent, specifications, previous, protected


def verify_references(predictions, previous):
    count = 0
    keys = [*METADATA, "scenario", "fold", "prediction"]
    for foundation in FOUNDATIONS:
        current = predictions[predictions.candidate.eq(foundation)].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        original = previous[previous.candidate.eq(foundation)].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(current[keys], original[keys], check_dtype=False)
        np.testing.assert_allclose(current.occupied_score_uncalibrated, original.occupied_score_uncalibrated, rtol=1e-12, atol=1e-12)
        count += len(current)
    return count


def foundation_comparisons(predictions, comparison, specifications):
    metrics = comparison.set_index(["scenario", "candidate"])
    grouped = predictions.groupby(["scenario", "candidate"])
    differences, corrections = [], []
    for candidate, spec in specifications.items():
        for scenario in SCENARIOS:
            reference = spec["foundation"]
            current, baseline = metrics.loc[(scenario, candidate)], metrics.loc[(scenario, reference)]
            differences.append({"scenario": scenario, "candidate": candidate, "reference": reference,
                **{f"{metric}_difference": current[metric] - baseline[metric] for metric in
                   ["balanced_accuracy", "accuracy", "empty_recall", "empty_precision", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]}})
            keys = [*METADATA, "scenario", "fold"]
            paired = grouped.get_group((scenario, candidate)).merge(grouped.get_group((scenario, reference)), on=keys,
                suffixes=("_candidate", "_reference"), validate="one_to_one")
            if len(paired) != len(grouped.get_group((scenario, candidate))):
                raise ValueError("Candidate and matching particle foundation must have identical evaluation metadata.")
            for state, rows in [("all", paired), ("empty", paired[paired.label.eq(0)]), ("occupied", paired[paired.label.eq(1)])]:
                correct, original = rows.prediction_candidate.eq(rows.label), rows.prediction_reference.eq(rows.label)
                corrections.append({"scenario": scenario, "candidate": candidate, "reference": reference, "state": state,
                    "rows": len(rows), "corrected_errors": int((correct & ~original).sum()), "introduced_errors": int((~correct & original).sum())})
    return pd.DataFrame(differences), pd.DataFrame(corrections)


def draw_matrix(axis, rows, metric, title, palette):
    matrix = rows.pivot(index="addition", columns="foundation", values=metric).reindex(index=list(ADDITIONS), columns=FOUNDATIONS) * 100
    picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap=palette, aspect="auto")
    axis.set_xticks(range(3), FOUNDATION_TITLES)
    axis.set_yticks(range(4), ["Particles alone", "+ Gas", "+ Temperature", "+ Humidity"])
    axis.set_title(title, fontsize=11)
    for row in range(4):
        for column in range(3):
            value = matrix.iloc[row, column]
            background = picture.cmap(picture.norm(value))
            luminance = sum(weight * component for weight, component in zip([0.2126, 0.7152, 0.0722], background[:3]))
            axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="black" if luminance > 0.5 else "white")
    return picture


def write_report(tables, specifications, destination):
    rows = tables["comparison"][tables["comparison"].candidate.isin(specifications)].copy()
    rows["foundation"] = rows.candidate.map(lambda name: specifications[name]["foundation"])
    rows["addition"] = rows.candidate.map(lambda name: specifications[name]["addition"])
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    for axis, (metric, title, palette) in zip(axes, [("balanced_accuracy", "Balanced accuracy: higher is better", "viridis"),
            ("false_empty_fraction_when_occupied", "Occupied wrongly called empty: lower is better", "viridis_r")]):
        picture = draw_matrix(axis, rows[rows.scenario.eq("original")], metric, title, palette)
        figure.colorbar(picture, ax=axis, shrink=0.8)
    figure.suptitle("Occupancy supporting measurements: original labels, already inspected dates", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(destination / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for axis, (scenario, title) in zip(axes, [("original", "Original labels"), ("plus_recalled_locked", "+ recalled absence"),
                                          ("plus_all_likely", "+ all likely absences")]):
        draw_matrix(axis, rows[rows.scenario.eq(scenario)], "balanced_accuracy", title, "viridis")
    figure.suptitle("Balanced accuracy by evidence scenario: different labelled datasets, not independent final tests", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(destination / "evidence_sensitivity.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Occupancy particle additions</title>",
        "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style></head><body>",
        "<h1>Occupancy: one supporting group at a time for three particle references</h1>",
        "<p>Twelve fixed configurations: PM2.5+PM10 five-minute, PM2.5+PM10 extended, PM1 extended; each alone or with gas (VOC+NOx), temperature (BME+SEN) or humidity (BME+SEN). Same balanced logistic classifier, labels, eight date folds and threshold. No combined supporting groups, new algorithm, background, clock, ensemble or deployment.</p>",
        "<p>All dates repeatedly inspected: exploratory, not independent prospective/chronological/cross-room validation. Original empty labels contain only131 adjacent readings. Evidence scenarios are different labelled datasets; classifiers are refitted in each, not a single frozen estimator tested on additional periods. Unknown nights remain unlabelled. The nested selector uses only training-side dates; earlier search still matters.</p>",
        "<p>Chart rates are percentages; CSV/HTML table rates are fractions. Longer context is startup readiness, not a mandatory fifteen-minute delay after actions. Full-input controls are archived excluded-day predictions, not fitted/selectable candidates. Scores are uncalibrated. Each addition must be compared with its matching particle foundation, not a different history.</p>",
        "<img src='comparison.png' alt='Original-label state rates for each supporting group and all three particle foundations'>",
        "<img src='evidence_sensitivity.png' alt='All three evidence scenarios for the twelve fixed configurations'>"]
    for title, table in [("All candidate and archived-control results", tables["comparison"]),
                         ("Changes against matching particle foundation", tables["foundation_differences"]),
                         ("Corrections and introduced errors against matching foundation", tables["foundation_corrections"]),
                         ("Equal-day consistency", tables["equal_day_summary"]), ("Action confirmations", tables["event_summary"]),
                         ("Per-day results", tables["per_day"])]:
        document.extend([f"<h2>{title}</h2><div class='scroll'>", table.round(5).to_html(index=False), "</div>"])
    document.append("<p>Read README.md for interpretation, limitations and the stopping point. No further combination or model search follows automatically.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Nine fixed supporting-group additions plus three unchanged particle references.")
    parser.add_argument("--check-only", action="store_true", help="Verify frozen features and partitions without fitting or writing.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    data, events, parent, specifications, previous, protected = load_frozen()
    partitions = parent["fold_partitions"]
    for partition in partitions:
        rows = data[data.evidence.isin(SCENARIOS[partition["scenario"]])]
        training = rows[rows.day.isin(partition["outer_training_days"])]
        validation = rows[rows.day.isin(partition["outer_validation_days"])]
        if inner_day_folds(training) != partition["inner_folds"] or len(training) != partition["training_rows"] or len(validation) != partition["validation_rows"]:
            raise ValueError("Existing inner/outer folds and row counts must remain unchanged.")
    print(f"Validated 12 fixed configurations, three unchanged references, 7510 common rows and {len(protected)} protected files.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy_empty_or_occupied",
        "candidates": specifications, "candidate_count": 12, "foundations": FOUNDATIONS, "additions": ADDITIONS,
        "model": parent["model"], "folds": parent["folds"], "fold_partitions": partitions, "scenarios": parent["scenarios"],
        "primary_scenario": "original", "raw_unique_readings": parent["raw_unique_readings"], "reading_sources": parent["reading_sources"],
        "labelled_union_rows": len(data), "excluded_labelled_rows": 0,
        "features": "Retain particle foundation features exactly and append only matching-history supporting group features from frozen occupancy history table. Temperature/humidity include the existing SEN-minus-BME contrast, only with both contributing measurements. Same causal windows and shared validity, no new transforms.",
        "selection": "Same three inner date folds within each outer training set only. Select among exactly twelve configurations by mean inner balanced accuracy, then fewer features, then name. No outer outcomes choose a fold candidate; copy selected held-out predictions, not an ensemble.",
        "archived_controls": "Previous 5min__all and 15min__all predictions are appended without refitting and excluded from selection. Refit all three particle foundations and reproduce 65814 prior labels/folds/decisions/probabilities to 1e-12.",
        "scope_limit": "No more than one supporting group per candidate; no individual-channel sweep, additional particle sets, clock, background, new family, hyperparameter, threshold, smoothing or ensemble search. No deployment or automatic next run.",
        "limitation": "Repeatedly inspected exploratory date folds, not fresh prospective/chronological/cross-room validation. Few independently labelled absences. Broader scenarios change ground truth and refit the classifier, not independent tests of a single frozen estimator.",
        "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    data[[*METADATA, *columns]].to_csv(DESTINATION / "labeled_features.csv.gz", index=False)
    predictions, inner_scores, rankings, selections = [], [], [], []
    fits = 0
    with threadpool_limits(limits=2):
        for partition in partitions:
            scenario, outer_fold = partition["scenario"], partition["outer_fold"]
            rows = data[data.evidence.isin(SCENARIOS[scenario])]
            training = rows[rows.day.isin(partition["outer_training_days"])]
            validation = rows[rows.day.isin(partition["outer_validation_days"])]
            local = []
            for inner_fold, excluded in enumerate(partition["inner_folds"]):
                inner_training = training[~training.day.isin(excluded)]
                inner_validation = training[training.day.isin(excluded)]
                if set(validation.day) & (set(inner_training.day) | set(inner_validation.day)):
                    raise ValueError("Outer validation dates leaked into selection.")
                for candidate, spec in specifications.items():
                    predicted = predict_fold(inner_training, inner_validation, spec["columns"])
                    fits += 1
                    local.append({"scenario": scenario, "outer_fold": outer_fold, "inner_fold": inner_fold, "candidate": candidate,
                                  "training_rows": len(inner_training), "validation_rows": len(inner_validation), **simple_scores(predicted)})
            selected, ranking = select_candidate(pd.DataFrame(local), specifications)
            inner_scores.extend(local)
            rankings.append(ranking.assign(scenario=scenario, outer_fold=outer_fold))
            selections.append({"scenario": scenario, "outer_fold": outer_fold, "selected_candidate": selected,
                               "outer_validation_days": partition["outer_validation_days"]})
            for candidate, spec in specifications.items():
                predicted = predict_fold(training, validation, spec["columns"])
                fits += 1
                predicted = predicted.assign(scenario=scenario, fold=outer_fold, candidate=candidate, selected_source=candidate)
                predictions.append(predicted)
                if candidate == selected:
                    predictions.append(predicted.assign(candidate=NESTED))
            print(f"Completed {scenario}, fold {outer_fold + 1}/8; training-only selection: {selected}.", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    reproduced = verify_references(predictions, previous)
    controls = previous[previous.candidate.isin(["5min__all", "15min__all"])].copy()
    controls.selected_source = "archived_full_input_control"
    predictions = pd.concat([predictions, controls], ignore_index=True)
    reporting = dict(specifications)
    control_protocol = json.loads((ROOT / "models/occupancy_sensor_groups_v1/protocol.json").read_text(encoding="utf-8"))
    reporting.update({name: control_protocol["candidates"][name] for name in ["5min__all", "15min__all"]})
    tables = summarize_predictions(predictions, events, reporting)
    tables["foundation_differences"], tables["foundation_corrections"] = foundation_comparisons(predictions, tables["comparison"], specifications)
    predictions.to_csv(DESTINATION / "out_of_fold_predictions.csv.gz", index=False)
    pd.DataFrame(inner_scores).to_csv(DESTINATION / "inner_scores.csv", index=False)
    pd.concat(rankings, ignore_index=True).to_csv(DESTINATION / "inner_rankings.csv", index=False)
    (DESTINATION / "selected_by_training_fold.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    write_report(tables, specifications, DESTINATION)
    verify_unchanged(protected)
    checks = {"classifier_fits": fits, "outer_partitions": len(partitions), "inner_partitions": 3 * len(partitions),
        "refitted_foundation_predictions_reproduced": reproduced, "training_only_scaler_checked": True,
        "outer_dates_excluded_from_inner_selection": True, "common_labelled_rows": len(data), "excluded_rows": 0,
        "protected_files_unchanged": len(protected), "models_deployed": False}
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(tables["comparison"].query("scenario == 'original'")[["candidate", "balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied"]].round(5).to_string(index=False), flush=True)
    print(f"Saved {DESTINATION.relative_to(ROOT)}; previous occupancy and all door results preserved.", flush=True)


if __name__ == "__main__":
    main()
