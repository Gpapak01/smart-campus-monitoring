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

from compare_occupancy_history import EXTENDED, METADATA, REFERENCE, ensure_new_destination, predict_fold, verify_unchanged
from compare_occupancy_moisture import metric_rows
from compare_occupancy_revisions import SCENARIOS, transition_results
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import METRICS


PARENT = ROOT / "models/occupancy_history_v1"
DESTINATION = ROOT / "models/occupancy_sensor_groups_v1"
GROUPS = {
    "gas": ["VOC", "NOx"],
    "temperature": ["BME_T", "SEN_T"],
    "humidity": ["BME_H", "SEN_H"],
    "particles": ["PM2.5", "PM10"],
}
HISTORIES = {"5min": REFERENCE, "15min": EXTENDED}
NESTED = "nested_training_selected"


def build_specifications(history_features):
    conditions = {"all": list(METRICS)}
    conditions.update({f"only_{group}": measurements for group, measurements in GROUPS.items()})
    conditions.update({f"without_{group}": [metric for metric in METRICS if metric not in measurements]
                       for group, measurements in GROUPS.items()})
    specifications = {}
    for history, parent_name in HISTORIES.items():
        for condition, measurements in conditions.items():
            contrasts = []
            if {"BME_T", "SEN_T"}.issubset(measurements):
                contrasts.append("SEN_minus_BME_T")
            if {"BME_H", "SEN_H"}.issubset(measurements):
                contrasts.append("SEN_minus_BME_H")
            columns = [column for column in history_features[parent_name]
                       if column.split("__")[0] in measurements or column in contrasts]
            if not columns or len(columns) != len(set(columns)):
                raise ValueError("Every candidate needs unique, nonempty sensor-only features.")
            specifications[f"{history}__{condition}"] = {"history": history, "sensor_set": condition,
                "measurements": list(measurements), "columns": columns, "feature_count": len(columns)}
    if len(specifications) != 18:
        raise ValueError("Only the eighteen predeclared group/history configurations are permitted.")
    return specifications


def inner_day_folds(training):
    days = sorted(training.day.unique())
    empty_days = sorted(training.loc[training.label.eq(0), "day"].unique())
    if len(empty_days) < 3:
        raise ValueError("Three inner folds need at least three empty-labelled training dates.")
    folds = [empty_days[offset::3] for offset in range(3)]
    for position, day in enumerate(sorted(set(days) - set(empty_days))):
        folds[position % 3].append(day)
    if sorted(day for fold in folds for day in fold) != days:
        raise ValueError("Inner date folds must cover the outer training dates exactly once.")
    for excluded in folds:
        if training[training.day.isin(excluded)].label.nunique() != 2 or training[~training.day.isin(excluded)].label.nunique() != 2:
            raise ValueError("Both states are required in each inner training/validation partition.")
    return folds


def select_candidate(scores, specifications):
    if not {"candidate", "inner_fold", "balanced_accuracy"}.issubset(scores.columns):
        raise ValueError("Explicit candidate and inner-fold identities are required.")
    if scores.duplicated(["candidate", "inner_fold"]).any() or set(scores.inner_fold) != {0, 1, 2}:
        raise ValueError("Every candidate must have one score in each original inner fold.")
    if not np.isfinite(scores.balanced_accuracy).all():
        raise ValueError("Every inner-fold score must be finite.")
    counts = scores.groupby("candidate").size()
    if set(counts.index) != set(specifications) or not counts.eq(3).all():
        raise ValueError("Selection requires all eighteen configurations in all three inner folds.")
    ranked = scores.groupby("candidate").balanced_accuracy.mean().reset_index(name="mean_inner_balanced_accuracy")
    ranked["feature_count"] = ranked.candidate.map(lambda name: specifications[name]["feature_count"])
    ranked = ranked.sort_values(["mean_inner_balanced_accuracy", "feature_count", "candidate"], ascending=[False, True, True]).reset_index(drop=True)
    return ranked.candidate.iloc[0], ranked


def simple_scores(rows):
    empty = rows.label.eq(0)
    occupied = rows.label.eq(1)
    empty_recall = float(rows.loc[empty, "prediction"].eq(0).mean())
    occupied_recall = float(rows.loc[occupied, "prediction"].eq(1).mean())
    return {"balanced_accuracy": (empty_recall + occupied_recall) / 2,
            "empty_recall": empty_recall, "occupied_recall": occupied_recall}


def load_frozen():
    manifest = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("independent_validation_passed"):
        raise ValueError("The preceding history comparison must be independently verified first.")
    for name, digest in manifest["outputs"].items():
        if checksum(PARENT / name) != digest:
            raise ValueError(f"Parent output changed: {name}")
    parent = json.loads((PARENT / "protocol.json").read_text(encoding="utf-8"))
    protected = dict(parent["source_hashes"])
    protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in PARENT.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_occupancy_sensor_groups.py"]:
        protected[name] = checksum(ROOT / name)
    for path in (ROOT / "reports/occupancy_sensor_group_build_checks").glob("*"):
        if path.is_file():
            protected[path.relative_to(ROOT).as_posix()] = checksum(path)
    verify_unchanged(protected)
    data = pd.read_csv(PARENT / "labeled_features.csv.gz", low_memory=False, float_precision="round_trip")
    data.timestamp_utc = pd.to_datetime(data.timestamp_utc, format="mixed", utc=True)
    if len(data) != 7510 or data.timestamp_utc.duplicated().any() or not data.eligible_15min.all():
        raise ValueError("The shared frozen labelled cohort must not change.")
    specifications = build_specifications(parent["features"])
    if not np.isfinite(data[parent["features"][EXTENDED]].to_numpy(dtype=float)).all():
        raise ValueError("Do not impute newly missing history or silently change candidate eligibility.")
    if parent["scenarios"] != {name: sorted(evidence) for name, evidence in SCENARIOS.items()}:
        raise ValueError("Existing label-evidence scenarios must remain separate.")
    events = pd.read_csv(ROOT / "data/events/prepared_v1/event_audit.csv", dtype="string", keep_default_na=False)
    previous = pd.read_csv(PARENT / "out_of_fold_predictions.csv.gz", float_precision="round_trip")
    previous.timestamp_utc = pd.to_datetime(previous.timestamp_utc, format="mixed", utc=True)
    return data, events, parent, specifications, previous, protected


def identity(candidate, specifications):
    if candidate == NESTED:
        return {"candidate": candidate, "history": "training_selected", "sensor_set": "training_selected"}
    return {"candidate": candidate, "history": specifications[candidate]["history"], "sensor_set": specifications[candidate]["sensor_set"]}


def summarize_predictions(predictions, events, specifications):
    pooled, days, folds, contexts, intervals, actions = [], [], [], [], [], []
    for (scenario, candidate), rows in predictions.groupby(["scenario", "candidate"]):
        rows = rows.sort_values("timestamp_utc").reset_index(drop=True)
        if rows.timestamp_utc.duplicated().any():
            raise ValueError("Each candidate must have one excluded-day prediction per timestamp.")
        metadata = {"scenario": scenario, **identity(candidate, specifications)}
        pooled.append({**metadata, **metric_rows(rows)})
        for day, group in rows.groupby("day"):
            days.append({**metadata, "day": day, **metric_rows(group)})
        for fold, group in rows.groupby("fold"):
            folds.append({**metadata, "fold": fold, **metric_rows(group)})
        for context, group in rows.groupby("door_context"):
            contexts.append({**metadata, "door_context": context, **metric_rows(group)})
        for interval, group in rows.groupby("interval"):
            intervals.append({**metadata, "interval": interval, "day": group.day.iloc[0], "evidence": group.evidence.iloc[0],
                              "state": "occupied" if group.label.iloc[0] else "empty", "rows": len(group),
                              "correct_fraction": float(group.prediction.eq(group.label).mean())})
        actions.extend({**metadata, **row} for row in transition_results(rows, events))
    pooled, days, actions = pd.DataFrame(pooled), pd.DataFrame(days), pd.DataFrame(actions)
    equal_day = days.groupby(["scenario", "candidate"]).balanced_accuracy.agg(days_with_both_classes="count", equal_day_mean_balanced_accuracy="mean").reset_index()
    action_summary = actions.groupby(["scenario", "candidate", "new_state"]).agg(
        eligible_actions=("event_id", "size"), confirmed_within_5min=("status", lambda values: values.eq("confirmed_3_readings").sum()),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    differences, corrections = [], []
    for (scenario, candidate), rows in predictions.groupby(["scenario", "candidate"]):
        references = [f"{specifications[candidate]['history']}__all"] if candidate != NESTED else ["5min__all", "15min__all"]
        for reference in references:
            baseline = predictions[predictions.scenario.eq(scenario) & predictions.candidate.eq(reference)]
            keys = [*METADATA, "scenario", "fold"]
            paired = rows.merge(baseline, on=keys, suffixes=("_candidate", "_reference"), validate="one_to_one")
            if len(paired) != len(rows) or len(paired) != len(baseline):
                raise ValueError("Comparison metadata, labels or folds do not match the reference.")
            current_metrics = pooled[pooled.scenario.eq(scenario) & pooled.candidate.eq(candidate)].iloc[0]
            reference_metrics = pooled[pooled.scenario.eq(scenario) & pooled.candidate.eq(reference)].iloc[0]
            differences.append({"scenario": scenario, "candidate": candidate, "reference": reference,
                                **{f"{metric}_difference": current_metrics[metric] - reference_metrics[metric]
                                   for metric in ["balanced_accuracy", "accuracy", "empty_recall", "empty_precision", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]}})
            for state, group in [("all", paired), ("empty", paired[paired.label.eq(0)]), ("occupied", paired[paired.label.eq(1)])]:
                correct = group.prediction_candidate.eq(group.label)
                previous = group.prediction_reference.eq(group.label)
                corrections.append({"scenario": scenario, "candidate": candidate, "reference": reference, "state": state,
                                    "rows": len(group), "corrected_errors": int((correct & ~previous).sum()),
                                    "introduced_errors": int((~correct & previous).sum())})
    return {"comparison": pooled, "per_day": days, "per_fold": pd.DataFrame(folds), "door_context": pd.DataFrame(contexts),
            "per_interval": pd.DataFrame(intervals), "equal_day_summary": equal_day, "event_response": actions,
            "event_summary": action_summary, "paired_differences": pd.DataFrame(differences), "corrections_and_regressions": pd.DataFrame(corrections)}


def verify_references(predictions, previous):
    for history, parent_name in HISTORIES.items():
        current = predictions[predictions.candidate.eq(f"{history}__all")].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        original = previous[previous.feature_set.eq(parent_name)].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        keys = [*METADATA, "fold", "scenario", "prediction"]
        pd.testing.assert_frame_equal(current[keys], original[keys], check_dtype=False)
        np.testing.assert_allclose(current.occupied_score_uncalibrated, original.occupied_score_uncalibrated, rtol=1e-12, atol=1e-12)


def write_report(tables, specifications, destination):
    primary = tables["comparison"].query("scenario == 'original' and candidate != @NESTED")
    conditions = list(dict.fromkeys(spec["sensor_set"] for spec in specifications.values()))
    figure, axes = plt.subplots(1, 2, figsize=(11, 6.5))
    for axis, (metric, title, palette) in zip(axes, [("balanced_accuracy", "Balanced accuracy: higher is better", "viridis"),
                                                   ("false_empty_fraction_when_occupied", "Occupied wrongly called empty: lower is better", "viridis_r")]):
        matrix = primary.pivot(index="sensor_set", columns="history", values=metric).reindex(index=conditions, columns=list(HISTORIES)) * 100
        picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap=palette, aspect="auto")
        axis.set_xticks([0, 1], ["5 min", "5 + 10/15 min"])
        axis.set_yticks(range(len(conditions)), [condition.replace("_", " ") for condition in conditions])
        axis.set_title(title, fontsize=10)
        for row in range(len(conditions)):
            for column in range(2):
                value = matrix.iloc[row, column]
                background = picture.cmap(picture.norm(value))
                luminance = sum(weight * component for weight, component in zip([0.2126, 0.7152, 0.0722], background[:3]))
                axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="black" if luminance > 0.5 else "white", fontsize=9)
        figure.colorbar(picture, ax=axis, shrink=0.8)
    figure.suptitle("Occupancy sensor groups: original labels, already inspected dates", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(destination / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Occupancy sensor-group comparison</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style></head><body>",
                "<h1>Occupancy step 2: four sensor groups, two retained histories</h1>",
                "<p>Eighteen fixed inputs: all sensors, each gas/temperature/humidity/particle group alone, and all sensors minus each group, at both history lengths. Same balanced logistic regression, threshold, rows and eight outer day folds. No individual-channel/particle-subset search, new algorithm, calendar/background/ensemble, relabelling or deployment.</p>",
                "<p>All dates already inspected: exploratory, not new independent, chronological or cross-room validation. Adjacent rows are correlated and original empty labels total only 131 readings. The largest fixed-candidate score is retrospective. The separately reported nested selector chooses on training-side inner date folds only; it is not an ensemble and does not undo earlier repeated exploration. All table rates are fractions, not percentages; only the chart uses percentages.</p><img src='comparison.png' alt='Primary original-label results for both histories and all nine physical sensor sets'>"]
    for title, table in [("All original-label candidates, no cherry-picking", tables["comparison"].query("scenario == 'original'")),
                         ("All three evidence scenarios", tables["comparison"]), ("Equal-day consistency", tables["equal_day_summary"]),
                         ("Action confirmations", tables["event_summary"]), ("Paired changes against the matching full-input reference", tables["paired_differences"]),
                         ("Per-day results", tables["per_day"])]:
        document.extend([f"<h2>{title}</h2><div class='scroll'>", table.round(5).to_html(index=False), "</div>"])
    document.append("<p>Relative sensor importance is not a causal explanation of occupancy or proof a measurement is universally useless. A standalone group and removing it from the full model test different questions. SEN/BME contrasts are retained only when both contributing measurements are present. All candidates retain the shared previous validity/history cohort, even when an omitted measurement was invalid elsewhere; no candidate gains rows by dropping a sensor. Unknown nights remain unlabelled. Door context is diagnostic metadata only. The original five-minute action-confirmation rule is unchanged. Read README.md for interpretation and limitations; no automatic next stage follows.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="One fixed physical-group occupancy comparison across both retained history versions.")
    parser.add_argument("--check-only", action="store_true", help="Validate frozen data, features and outer/inner partitions without fitting or writing.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    data, events, parent, specifications, previous, protected = load_frozen()
    partitions = []
    for scenario, evidence in SCENARIOS.items():
        rows = data[data.evidence.isin(evidence)]
        for outer_fold, excluded in enumerate(parent["folds"]):
            training = rows[~rows.day.isin(excluded)]
            validation = rows[rows.day.isin(excluded)]
            inner_folds = inner_day_folds(training)
            if set(training.day) & set(validation.day) or not len(validation):
                raise ValueError("Original excluded-day evaluation partition failed.")
            partitions.append({"scenario": scenario, "outer_fold": outer_fold, "outer_training_days": sorted(training.day.unique()),
                               "outer_validation_days": sorted(validation.day.unique()), "inner_folds": inner_folds,
                               "training_rows": len(training), "training_empty_rows": int(training.label.eq(0).sum()),
                               "validation_rows": len(validation), "validation_empty_rows": int(validation.label.eq(0).sum())})
    print(f"Validated 18 configurations, both history controls, 24 outer partitions, 72 inner partitions and {len(protected)} protected files.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy_empty_or_occupied",
                "purpose": "Fixed physical-group removal/standalone comparison, retaining both histories; not an exhaustive sensor search.",
                "groups": GROUPS, "candidates": specifications, "candidate_count": 18, "histories": HISTORIES,
                "model": parent["model"], "folds": parent["folds"], "scenarios": parent["scenarios"], "primary_scenario": "original",
                "raw_unique_readings": parent["raw_unique_readings"], "reading_sources": parent["reading_sources"],
                "labelled_union_rows": len(data), "eligibility": parent["eligibility"], "history": parent["history"],
                "comparison": "Identical previous cohort for every candidate; refit only fixed logistic coefficients/preprocessing. Full-input controls must reproduce Step25 predictions and scores. No new download/label/source or relaxed eligibility for reduced sensor sets.",
                "selection": "Within each existing outer training set only, three date folds distribute empty-labelled training dates round-robin, then other training dates round-robin. Choose mean inner-fold balanced accuracy, then fewer features, then candidate name; copy that candidate's excluded-day predictions into one nested selector stream. No outer scores choose its fold candidate.",
                "scope_limit": "Physical groups only. No individual-channel or PM-subset sweep, added raw/lag/rate features, different family, calendar/background, ensemble, threshold/smoothing search or deployment.",
                "limitation": "All eighteen dates repeatedly inspected. Eighteen configurations amplify exploratory selection uncertainty. Classifier folds are not chronological. Few independent empty periods; different evidence scenarios are different datasets. Nested exclusion does not create independent validation. No statistical superiority or physical-cause claim.",
                "source_hashes": protected, "script_sha256": checksum(Path(__file__)), "fold_partitions": partitions}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    predictions, inner_scores, rankings, selections = [], [], [], []
    fits = 0
    with threadpool_limits(limits=2):
        for partition in partitions:
            scenario, outer_fold = partition["scenario"], partition["outer_fold"]
            rows = data[data.evidence.isin(SCENARIOS[scenario])]
            training = rows[rows.day.isin(partition["outer_training_days"])]
            validation = rows[rows.day.isin(partition["outer_validation_days"])]
            local_scores = []
            for inner_fold, excluded in enumerate(partition["inner_folds"]):
                inner_training = training[~training.day.isin(excluded)]
                inner_validation = training[training.day.isin(excluded)]
                if set(inner_training.day) & set(validation.day) or set(inner_validation.day) & set(validation.day):
                    raise ValueError("Outer validation dates leaked into an inner comparison.")
                for candidate, spec in specifications.items():
                    predicted = predict_fold(inner_training, inner_validation, spec["columns"])
                    fits += 1
                    local_scores.append({"scenario": scenario, "outer_fold": outer_fold, "inner_fold": inner_fold,
                                         "candidate": candidate, "training_rows": len(inner_training), "validation_rows": len(inner_validation),
                                         **simple_scores(predicted)})
            selected, ranking = select_candidate(pd.DataFrame(local_scores), specifications)
            inner_scores.extend(local_scores)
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
            print(f"Completed {scenario}, outer fold {outer_fold + 1}/8; training-only selection: {selected}.", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    verify_references(predictions, previous)
    tables = summarize_predictions(predictions, events, specifications)
    predictions.to_csv(DESTINATION / "out_of_fold_predictions.csv.gz", index=False)
    pd.DataFrame(inner_scores).to_csv(DESTINATION / "inner_scores.csv", index=False)
    pd.concat(rankings, ignore_index=True).to_csv(DESTINATION / "inner_rankings.csv", index=False)
    (DESTINATION / "selected_by_training_fold.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    write_report(tables, specifications, DESTINATION)
    verify_unchanged(protected)
    checks = {"classifier_fits": fits, "outer_partitions": len(partitions), "inner_partitions": len(partitions) * 3,
              "reference_predictions_and_scores_reproduced": True, "training_only_scaler_checked": True,
              "no_outer_date_in_inner_training_or_selection": True, "protected_files_unchanged": len(protected), "models_deployed": False}
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(tables["comparison"].query("scenario == 'original'")[["candidate", "balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied"]].round(5).to_string(index=False), flush=True)
    print(f"Saved {DESTINATION.relative_to(ROOT)}; previous occupancy and all door results preserved.", flush=True)


if __name__ == "__main__":
    main()
