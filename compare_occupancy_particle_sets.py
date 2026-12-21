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

from compare_occupancy_history import METADATA, build_histories, ensure_new_destination, predict_fold, verify_unchanged
from compare_occupancy_revisions import SCENARIOS
from compare_occupancy_sensor_groups import HISTORIES, NESTED, inner_day_folds, simple_scores, summarize_predictions
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum


PARENT = ROOT / "models/occupancy_sensor_groups_v1"
HISTORY = ROOT / "models/occupancy_history_v1"
DESTINATION = ROOT / "models/occupancy_particle_sets_v1"
PARTICLE_SETS = {
    "pm1": ["PM1"],
    "pm25": ["PM2.5"],
    "pm4": ["PM4"],
    "pm10": ["PM10"],
    "pm25_pm10": ["PM2.5", "PM10"],
    "pm1_pm25_pm10": ["PM1", "PM2.5", "PM10"],
    "all_particles": ["PM1", "PM2.5", "PM4", "PM10"],
}
PARTICLE_REFERENCE = "pm25_pm10"


def build_specifications():
    specifications = {}
    for history in HISTORIES:
        for name, measurements in PARTICLE_SETS.items():
            columns = [f"{metric}__minus_mean_{minutes}min" for metric in measurements for minutes in [1, 5]]
            columns.extend(f"{metric}__std_5min" for metric in measurements)
            if history == "15min":
                columns.extend(f"{metric}__{statistic}_{minutes}min" for minutes in [10, 15]
                               for metric in measurements for statistic in ["minus_mean", "std"])
            specifications[f"{history}__{name}"] = {"history": history, "sensor_set": name,
                "measurements": measurements, "columns": columns, "feature_count": len(columns)}
    if len(specifications) != 14:
        raise ValueError("Exactly seven fixed particle sets at each of two histories are required.")
    return specifications


def build_particle_history(raw, base_history, metric):
    if metric not in {"PM1", "PM2.5", "PM4", "PM10"}:
        raise ValueError("Only the four particle measurements are permitted.")
    if raw.timestamp_utc.duplicated().any() or base_history.timestamp_utc.duplicated().any():
        raise ValueError("Raw and base history timestamps must be unique.")
    if not raw.ID.eq(36).all():
        raise ValueError("Occupancy particle experiments belong to board 0036 only.")
    frame = base_history[["timestamp_utc", "history_start_utc"]].merge(
        raw[["timestamp_utc", metric]], on="timestamp_utc", how="left", validate="one_to_one")
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True)
    invalid = ~np.isfinite(frame[metric]) | frame[metric].lt(0)
    breaks = frame.history_start_utc.ne(frame.history_start_utc.shift()) | invalid | invalid.shift(fill_value=True)
    pieces = []
    for _, segment in frame.loc[~invalid].groupby(breaks.cumsum()[~invalid], sort=False):
        values = segment.set_index("timestamp_utc")[metric].astype(float)
        output = pd.DataFrame(index=values.index)
        for minutes in [1, 5, 10, 15]:
            rolling = values.rolling(f"{minutes}min", min_periods=2)
            output[f"{metric}__minus_mean_{minutes}min"] = values - rolling.mean()
            if minutes != 1:
                output[f"{metric}__std_{minutes}min"] = rolling.std()
        output[f"{metric}__history_start_utc"] = values.index[0]
        output[f"{metric}__ready_15min"] = (values.index - values.index[0]).total_seconds() >= 900
        pieces.append(output.reset_index())
    if not pieces:
        raise ValueError(f"No valid history remains for {metric}.")
    return pd.concat(pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)


def select_candidate(scores, specifications):
    required = {"candidate", "inner_fold", "balanced_accuracy"}
    if not required.issubset(scores.columns) or scores.duplicated(["candidate", "inner_fold"]).any():
        raise ValueError("Selection needs unique explicit candidate and inner-fold scores.")
    if set(scores.candidate) != set(specifications) or set(scores.inner_fold) != {0, 1, 2}:
        raise ValueError("Only the fourteen fixed candidates and three inner folds are permitted.")
    if not scores.groupby("candidate").size().eq(3).all() or not np.isfinite(scores.balanced_accuracy).all():
        raise ValueError("Every candidate must have three finite inner-fold scores.")
    ranking = scores.groupby("candidate").balanced_accuracy.mean().reset_index(name="mean_inner_balanced_accuracy")
    ranking["feature_count"] = ranking.candidate.map(lambda name: specifications[name]["feature_count"])
    ranking = ranking.sort_values(["mean_inner_balanced_accuracy", "feature_count", "candidate"],
                                 ascending=[False, True, True]).reset_index(drop=True)
    return ranking.candidate.iloc[0], ranking


def load_frozen():
    manifest = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("independent_validation_passed"):
        raise ValueError("The preceding physical-group comparison must be independently verified.")
    for name, digest in manifest["outputs"].items():
        if checksum(PARENT / name) != digest:
            raise ValueError(f"Parent output changed: {name}")
    parent = json.loads((PARENT / "protocol.json").read_text(encoding="utf-8"))
    protected = dict(parent["source_hashes"])
    protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in PARENT.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_occupancy_particle_sets.py", "compare_occupancy_history.py",
                 "compare_occupancy_sensor_groups.py", "plot_experiment_events.py", "prepare_experiment_labels.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    data = pd.read_csv(HISTORY / "labeled_features.csv.gz", low_memory=False, float_precision="round_trip")
    data.timestamp_utc = pd.to_datetime(data.timestamp_utc, format="mixed", utc=True)
    if len(data) != 7510 or data.timestamp_utc.duplicated().any() or not data.eligible_15min.all():
        raise ValueError("The frozen labelled cohort must not change.")
    label_manifest, raw, events, _ = load_inputs(ROOT / "data/events/prepared_v1")
    if len(raw) != parent["raw_unique_readings"] or label_manifest["reading_sources"] != parent["reading_sources"]:
        raise ValueError("No new snapshot may silently enter the frozen particle comparison.")
    base, invalid = build_histories(raw)
    history_protocol = json.loads((HISTORY / "protocol.json").read_text(encoding="utf-8"))
    rebuilt = data[METADATA].merge(base, on="timestamp_utc", how="left", validate="one_to_one")
    for column in history_protocol["features"][HISTORIES["15min"]]:
        np.testing.assert_allclose(data[column], rebuilt[column], rtol=1e-10, atol=1e-10, err_msg=column)
    for metric in ["PM1", "PM4"]:
        history = build_particle_history(raw, base, metric)
        data = data.merge(history, on="timestamp_utc", how="left", validate="one_to_one")
        if not data[f"{metric}__ready_15min"].fillna(False).all():
            raise ValueError(f"{metric} would alter history eligibility; stop rather than silently drop labelled rows.")
    specifications = build_specifications()
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    if not np.isfinite(data[columns].to_numpy(dtype=float)).all():
        raise ValueError("All candidates need finite histories on every original labelled timestamp.")
    for history in HISTORIES:
        expected = parent["candidates"][f"{history}__only_particles"]["columns"]
        if specifications[f"{history}__{PARTICLE_REFERENCE}"]["columns"] != expected:
            raise ValueError("Existing particle reference feature order must reproduce exactly.")
    if parent["scenarios"] != {name: sorted(evidence) for name, evidence in SCENARIOS.items()}:
        raise ValueError("Label scenarios changed.")
    previous = pd.read_csv(PARENT / "out_of_fold_predictions.csv.gz", float_precision="round_trip")
    previous.timestamp_utc = pd.to_datetime(previous.timestamp_utc, format="mixed", utc=True)
    return data, events, parent, specifications, previous, protected, invalid


def verify_references(predictions, previous):
    count = 0
    for history in HISTORIES:
        current = predictions[predictions.candidate.eq(f"{history}__{PARTICLE_REFERENCE}")].sort_values(
            ["scenario", "timestamp_utc"]).reset_index(drop=True)
        original = previous[previous.candidate.eq(f"{history}__only_particles")].sort_values(
            ["scenario", "timestamp_utc"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(current[[*METADATA, "scenario", "fold", "prediction"]],
                                      original[[*METADATA, "scenario", "fold", "prediction"]], check_dtype=False)
        np.testing.assert_allclose(current.occupied_score_uncalibrated, original.occupied_score_uncalibrated,
                                   rtol=1e-12, atol=1e-12)
        count += len(current)
    return count


def particle_differences(tables):
    rows = []
    for _, candidate in tables["comparison"].iterrows():
        if candidate.candidate == NESTED or candidate.sensor_set == "all":
            continue
        reference = tables["comparison"].query("scenario == @candidate.scenario and history == @candidate.history and sensor_set == @PARTICLE_REFERENCE").iloc[0]
        rows.append({"scenario": candidate.scenario, "candidate": candidate.candidate, "reference": reference.candidate,
                     **{f"{metric}_difference": candidate[metric] - reference[metric] for metric in
                        ["balanced_accuracy", "empty_recall", "empty_precision", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]}})
    return pd.DataFrame(rows)


def write_report(tables, destination):
    conditions = list(PARTICLE_SETS)
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    primary = tables["comparison"].query("scenario == 'original' and sensor_set != 'all' and candidate != @NESTED")
    for axis, (metric, title, palette) in zip(axes, [("balanced_accuracy", "Balanced accuracy: higher is better", "viridis"),
            ("false_empty_fraction_when_occupied", "Occupied wrongly called empty: lower is better", "viridis_r")]):
        matrix = primary.pivot(index="sensor_set", columns="history", values=metric).reindex(index=conditions, columns=list(HISTORIES)) * 100
        picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap=palette, aspect="auto")
        axis.set_xticks([0, 1], ["5 min", "5 + 10/15 min"])
        axis.set_yticks(range(len(conditions)), [" + ".join(PARTICLE_SETS[name]) for name in conditions])
        axis.set_title(title, fontsize=10)
        for row in range(len(conditions)):
            for column in range(2):
                value = matrix.iloc[row, column]
                background = picture.cmap(picture.norm(value))
                luminance = sum(weight * component for weight, component in zip([0.2126, 0.7152, 0.0722], background[:3]))
                axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="black" if luminance > 0.5 else "white")
        figure.colorbar(picture, ax=axis, shrink=0.8)
    figure.suptitle("Occupancy particles: original labels, already inspected dates", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(destination / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(14, 6), sharey=True)
    for axis, (scenario, title) in zip(axes, [("original", "Original labels"), ("plus_recalled_locked", "+ recalled absence"),
                                           ("plus_all_likely", "+ all likely absences")]):
        selected = tables["comparison"].query("scenario == @scenario and sensor_set != 'all' and candidate != @NESTED")
        matrix = selected.pivot(index="sensor_set", columns="history", values="balanced_accuracy").reindex(index=conditions, columns=list(HISTORIES)) * 100
        picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap="viridis", aspect="auto")
        axis.set_title(title)
        axis.set_xticks([0, 1], ["5 min", "Extended"])
        axis.set_yticks(range(len(conditions)), [" + ".join(PARTICLE_SETS[name]) for name in conditions])
        for row in range(len(conditions)):
            for column in range(2):
                value = matrix.iloc[row, column]
                axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="black" if value >= 55 else "white")
    figure.suptitle("Balanced accuracy by evidence scenario: different labelled datasets, not independent final tests", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(destination / "evidence_sensitivity.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Occupancy particle comparison</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style></head><body>",
                "<h1>Occupancy: seven fixed particle sets at both histories</h1>",
                "<p>Board 0036 only. Same balanced logistic regression, labels, source snapshots, eight excluded-day folds and threshold. Four individual particles, PM2.5+PM10 reference, PM1+PM2.5+PM10 and all four. No supporting gas/temperature/humidity additions, new model family, clock, background, ensemble or deployment.</p>",
                "<p>Exploratory: all dates have already been inspected. Adjacent rows are correlated and original empty labels total only 131. Original and broader recalled/likely evidence scenarios are different datasets, not independent final tests. The nested selector chooses only among the fourteen particle candidates on training-side inner date folds. Full-input controls are archived held-out predictions, not extra fitted candidates.</p>",
                "<p>Chart rates are percentages; CSV/HTML table rates are fractions. Longer history is startup context, not a mandatory fifteen-minute delay after every event. Scores are uncalibrated. Action timing and empty-state precision matter separately from balanced accuracy.</p>",
                "<img src='comparison.png' alt='Original-label results for all seven particle sets at both histories'>",
                "<img src='evidence_sensitivity.png' alt='Balanced accuracy for every particle configuration under all three evidence scenarios'>"]
    for title, table in [("All candidates and archived full-input controls", tables["comparison"]),
                         ("Equal-day consistency", tables["equal_day_summary"]), ("Action confirmations", tables["event_summary"]),
                         ("Differences against matching PM2.5+PM10 reference", tables["particle_reference_differences"]),
                         ("Per-day results", tables["per_day"])]:
        document.extend([f"<h2>{title}</h2><div class='scroll'>", table.round(5).to_html(index=False), "</div>"])
    document.append("<p>See README.md for interpretation, retained candidates and limitations. No subsequent supporting-measurement comparison has run automatically.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Fourteen fixed occupancy particle/history configurations; all prior artifacts preserved.")
    parser.add_argument("--check-only", action="store_true", help="Verify frozen inputs and new histories without fitting/writing.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    data, events, parent, specifications, previous, protected, invalid = load_frozen()
    partitions = parent["fold_partitions"]
    for partition in partitions:
        rows = data[data.evidence.isin(SCENARIOS[partition["scenario"]])]
        training = rows[rows.day.isin(partition["outer_training_days"])]
        validation = rows[rows.day.isin(partition["outer_validation_days"])]
        if inner_day_folds(training) != partition["inner_folds"] or len(training) != partition["training_rows"] or len(validation) != partition["validation_rows"]:
            raise ValueError("Original inner/outer folds and row counts must remain unchanged.")
    print(f"Validated 14 fixed configurations, {len(data)} common labelled rows, PM1/PM4 readiness and {len(protected)} protected files.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy_empty_or_occupied",
                "candidates": specifications, "candidate_count": 14, "particle_sets": PARTICLE_SETS, "histories": HISTORIES,
                "reference_particle_set": PARTICLE_REFERENCE, "model": parent["model"], "folds": parent["folds"],
                "scenarios": parent["scenarios"], "primary_scenario": "original", "raw_unique_readings": parent["raw_unique_readings"],
                "reading_sources": parent["reading_sources"], "labelled_union_rows": len(data), "excluded_labelled_rows": 0,
                "invalid_base_packets": invalid, "fold_partitions": partitions,
                "history": "Same causal trailing mean deviations/std as occupancy history step; ddof1, right closed, UTC day/gap>45s/base-invalid reset. PM1/PM4 additionally reset on their own invalid value. Same 7510 eligible rows for every configuration, no relaxed validity.",
                "selection": "Within outer training dates only: same three inner grouped-day folds. Highest mean inner balanced accuracy, then fewer features, then name. Only fourteen particle candidates are eligible; copy selected held-out predictions, never choose using outer outcomes.",
                "archived_controls": "Append previous 5min__all and 15min__all excluded-day predictions without refitting. Refit PM2.5+PM10 at both histories and reproduce all 43876 previous reference labels/folds/decisions/scores to 1e-12.",
                "scope_limit": "No extra group combinations, ratios, new raw-level/lag/rate inputs, clocks, background, model families, ensembles, thresholds or smoothing. No deployment or automatic next experiment.",
                "limitation": "Repeatedly inspected exploratory date folds, not independent prospective/chronological/cross-room validation. Few confirmed empty periods; different evidence scenarios are different datasets. Do not select solely on the largest primary score.",
                "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    columns = sorted({column for spec in specifications.values() for column in spec["columns"]})
    data[[*METADATA, *columns]].to_csv(DESTINATION / "labeled_particle_features.csv.gz", index=False)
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
    full_controls = previous[previous.candidate.isin(["5min__all", "15min__all"])].copy()
    full_controls.selected_source = "archived_full_input_control"
    predictions = pd.concat([predictions, full_controls], ignore_index=True)
    reporting = dict(specifications)
    reporting.update({name: parent["candidates"][name] for name in ["5min__all", "15min__all"]})
    tables = summarize_predictions(predictions, events, reporting)
    tables["particle_reference_differences"] = particle_differences(tables)
    predictions.to_csv(DESTINATION / "out_of_fold_predictions.csv.gz", index=False)
    pd.DataFrame(inner_scores).to_csv(DESTINATION / "inner_scores.csv", index=False)
    pd.concat(rankings, ignore_index=True).to_csv(DESTINATION / "inner_rankings.csv", index=False)
    (DESTINATION / "selected_by_training_fold.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    write_report(tables, DESTINATION)
    verify_unchanged(protected)
    checks = {"classifier_fits": fits, "outer_partitions": len(partitions), "inner_partitions": 3 * len(partitions),
              "reference_prediction_rows_reproduced": reproduced, "training_only_scaler_checked": True,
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
