import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from compare_occupancy_moisture import metric_rows
from compare_occupancy_revisions import SCENARIOS, revised_intervals, transition_results
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum
from train_experiment_models import METRICS, fit_pipeline


PARENT = ROOT / "models/occupancy_sensitivity_v2"
FEATURE_SOURCE = ROOT / "models/occupancy_moisture_v1"
LABELS = ROOT / "data/events/prepared_v1"
REVISED_LABELS = ROOT / "data/events/occupancy_revision_v2"
DESTINATION = ROOT / "models/occupancy_history_v1"
REFERENCE = "changes_5min"
EXTENDED = "changes_5min_plus_10_15min"
METADATA = ["timestamp_utc", "SEQ", "day", "label", "interval", "evidence", "door_context"]


def build_histories(readings):
    frame = readings.sort_values("timestamp_utc").reset_index(drop=True).copy()
    if frame.empty or frame.timestamp_utc.duplicated().any() or not frame.ID.eq(36).all():
        raise ValueError("Unique, nonempty board 0036 readings are required.")
    frame[METRICS] = frame[METRICS].astype(float)
    frame["day"] = frame.timestamp_utc.dt.strftime("%Y-%m-%d")
    sen_columns = ["PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx", "SEN_T", "SEN_H"]
    invalid = frame[sen_columns].eq(0).all(axis=1) | ~np.isfinite(frame[METRICS]).all(axis=1)
    invalid |= ~frame.BME_T.between(-40, 85) | ~frame.SEN_T.between(-40, 85)
    invalid |= ~frame.BME_H.between(0, 100) | ~frame.SEN_H.between(0, 100)
    invalid |= frame[["PM2.5", "PM10"]].lt(0).any(axis=1)
    breaks = frame.timestamp_utc.diff().dt.total_seconds().gt(45) | frame.day.ne(frame.day.shift())
    breaks |= invalid | invalid.shift(fill_value=True)
    pieces = []
    for _, segment in frame.loc[~invalid].groupby(breaks.cumsum()[~invalid], sort=False):
        values = segment.set_index("timestamp_utc")[METRICS]
        output = pd.DataFrame(index=values.index)
        for minutes in [1, 5, 10, 15]:
            rolling = values.rolling(f"{minutes}min", min_periods=2)
            means, deviations = rolling.mean(), rolling.std()
            for metric in METRICS:
                output[f"{metric}__minus_mean_{minutes}min"] = values[metric] - means[metric]
                if minutes != 1:
                    output[f"{metric}__std_{minutes}min"] = deviations[metric]
        output["SEN_minus_BME_T"] = values.SEN_T - values.BME_T
        output["SEN_minus_BME_H"] = values.SEN_H - values.BME_H
        output["history_start_utc"] = values.index[0]
        age = (values.index - values.index[0]).total_seconds()
        output["history_ready_5min"] = age >= 300
        output["history_ready_15min"] = age >= 900
        pieces.append(output.reset_index())
    if not pieces:
        raise ValueError("No valid history segments remain.")
    result = pd.concat(pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    return result, int(invalid.sum())


def feature_sets(reference_columns):
    if len(reference_columns) != 26 or len(set(reference_columns)) != 26:
        raise ValueError("The archived 26-feature occupancy reference must be retained.")
    additions = [f"{metric}__{statistic}_{minutes}min" for minutes in [10, 15]
                 for metric in METRICS for statistic in ["minus_mean", "std"]]
    return {REFERENCE: list(reference_columns), EXTENDED: [*reference_columns, *additions]}


def ensure_new_destination(destination):
    if destination.exists():
        raise FileExistsError(f"Existing results are preserved: {destination}")


def verify_unchanged(protected):
    for name, digest in protected.items():
        if checksum(ROOT / name) != digest:
            raise ValueError(f"Protected source changed: {name}")


def load_frozen():
    for directory in [PARENT, FEATURE_SOURCE, REVISED_LABELS]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, digest in manifest["outputs"].items():
            if checksum(directory / name) != digest:
                raise ValueError(f"Source manifest mismatch: {directory.name}/{name}")
    parent = json.loads((PARENT / "protocol.json").read_text(encoding="utf-8"))
    if parent["scenarios"] != {name: sorted(evidence) for name, evidence in SCENARIOS.items()}:
        raise ValueError("Label-evidence scenarios changed.")
    manifest, raw, events, _ = load_inputs(LABELS)
    if len(raw) != 135342 or len(manifest["reading_sources"]) != 2:
        raise ValueError("The frozen source inventory changed; no new snapshot may enter this trial.")
    saved = pd.read_csv(FEATURE_SOURCE / "labeled_features.csv.gz", low_memory=False)
    saved.timestamp_utc = pd.to_datetime(saved.timestamp_utc, format="mixed", utc=True)
    saved.history_start_utc = pd.to_datetime(saved.history_start_utc, format="mixed", utc=True)
    if len(saved) != 7510 or saved.timestamp_utc.duplicated().any():
        raise ValueError("Frozen labelled feature inventory changed.")
    intervals = pd.read_csv(LABELS / "intervals.csv", keep_default_na=False)
    revised, reproduced = revised_intervals(intervals, events, saved)
    interval_keys = ["interval_id", "start_utc", "end_utc_exclusive", "occupancy_state", "label_evidence", "occupancy_candidate"]
    expected_intervals = pd.read_csv(REVISED_LABELS / "intervals.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(revised[interval_keys].astype(str), expected_intervals[interval_keys].astype(str))
    label_keys = ["label", "interval", "evidence", "door_context"]
    pd.testing.assert_frame_equal(saved[label_keys], reproduced[label_keys], check_dtype=False)
    history, invalid = build_histories(raw)
    specifications = feature_sets(parent["features"]["changes"])
    common = saved[METADATA + specifications[REFERENCE]].merge(history, on="timestamp_utc", how="left", suffixes=("", "_rebuilt"), validate="one_to_one")
    if common.history_start_utc.isna().any():
        raise ValueError("A saved labelled row is outside the rebuilt valid history.")
    np.testing.assert_array_equal(common.history_start_utc, saved.history_start_utc)
    for column in specifications[REFERENCE]:
        np.testing.assert_allclose(common[column], common[f"{column}_rebuilt"], rtol=1e-10, atol=1e-10, err_msg=column)
    if not common.history_ready_5min.all():
        raise ValueError("A saved baseline row lacks its original five-minute history.")
    finite = np.isfinite(common[specifications[EXTENDED]].to_numpy(dtype=float)).all(axis=1)
    common["eligible_15min"] = common.history_ready_15min & finite
    common["exclusion_reason"] = np.where(common.eligible_15min, "", np.where(~common.history_ready_15min, "less_than_15_continuous_minutes", "non_finite_extended_feature"))
    if sorted(day for fold in parent["folds"] for day in fold) != sorted(saved.day.unique()):
        raise ValueError("Original grouped-day folds changed.")
    prior = pd.read_csv(PARENT / "out_of_fold_predictions.csv.gz", low_memory=False)
    prior = prior[prior.model.eq("logistic_regression") & prior.feature_set.eq("changes")].copy()
    prior.timestamp_utc = pd.to_datetime(prior.timestamp_utc, format="mixed", utc=True)
    protected = {}
    for directory in ["data", "models", "reports", "LOST DATA", "KIOS", "dashboard", "dashboard_mockup", "THESIS SUBMISSION"]:
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                protected[path.relative_to(ROOT).as_posix()] = checksum(path)
    for name in [Path(__file__).name, "test_occupancy_history.py", "train_experiment_models.py", "compare_occupancy_revisions.py",
                 "compare_occupancy_moisture.py", "plot_experiment_events.py", "prepare_experiment_labels.py", "download_experiment_data.py"]:
        protected[name] = checksum(ROOT / name)
    return common, events, parent, specifications, prior, manifest, invalid, protected


def predict_fold(training, validation, columns):
    if training.label.nunique() != 2 or set(training.day) & set(validation.day):
        raise ValueError("Training needs both classes and must exclude complete validation dates.")
    pipeline = fit_pipeline("logistic_regression", training[columns], training.label.astype(int))
    np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, training[columns].mean().to_numpy(), rtol=1e-12, atol=1e-12)
    model = pipeline.named_steps["model"]
    if model.C != 1 or model.class_weight != "balanced" or model.max_iter != 1500 or model.random_state != 42:
        raise ValueError("The fixed reference classifier settings changed.")
    rows = validation[METADATA].copy()
    rows["prediction"] = pipeline.predict(validation[columns])
    rows["occupied_score_uncalibrated"] = pipeline.predict_proba(validation[columns])[:, 1]
    np.testing.assert_array_equal(rows.prediction, rows.occupied_score_uncalibrated.gt(0.5).astype(int))
    return rows


def compare_predictions(predictions, events):
    comparison, daily, contexts, intervals, responses, folds = [], [], [], [], [], []
    for (scenario, feature_set), rows in predictions.groupby(["scenario", "feature_set"], sort=False):
        rows = rows.sort_values("timestamp_utc").reset_index(drop=True)
        if rows.timestamp_utc.duplicated().any():
            raise ValueError("Duplicate excluded-day predictions.")
        identity = {"scenario": scenario, "feature_set": feature_set}
        comparison.append({**identity, **metric_rows(rows)})
        for day, group in rows.groupby("day"):
            daily.append({**identity, "day": day, **metric_rows(group)})
        for door, group in rows.groupby("door_context"):
            contexts.append({**identity, "door_context": door, **metric_rows(group)})
        for fold, group in rows.groupby("fold"):
            folds.append({**identity, "fold": fold, **metric_rows(group)})
        for interval, group in rows.groupby("interval"):
            intervals.append({**identity, "interval": interval, "day": group.day.iloc[0], "evidence": group.evidence.iloc[0],
                              "state": "occupied" if group.label.iloc[0] else "empty", "rows": len(group),
                              "correct_fraction": float(group.prediction.eq(group.label).mean())})
        responses.extend({**identity, **row} for row in transition_results(rows, events))
    comparison, daily, responses = pd.DataFrame(comparison), pd.DataFrame(daily), pd.DataFrame(responses)
    differences, corrections = [], []
    for scenario, rows in comparison.groupby("scenario"):
        reference = rows.set_index("feature_set").loc[REFERENCE]
        extended = rows.set_index("feature_set").loc[EXTENDED]
        differences.append({"scenario": scenario, **{f"{metric}_difference": extended[metric] - reference[metric] for metric in
                           ["accuracy", "balanced_accuracy", "empty_recall", "occupied_recall", "empty_precision", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]}})
        selected = predictions[predictions.scenario.eq(scenario)]
        keys = METADATA + ["scenario", "fold"]
        first = selected[selected.feature_set.eq(REFERENCE)]
        second = selected[selected.feature_set.eq(EXTENDED)]
        paired = first.merge(second, on=keys, suffixes=("_reference", "_extended"), validate="one_to_one")
        if len(paired) != len(first) or len(paired) != len(second):
            raise ValueError("Candidate labels, timestamps or folds do not match.")
        for state, group in [("all", paired), ("empty", paired[paired.label.eq(0)]), ("occupied", paired[paired.label.eq(1)])]:
            reference_correct = group.prediction_reference.eq(group.label)
            extended_correct = group.prediction_extended.eq(group.label)
            corrections.append({"scenario": scenario, "state": state, "rows": len(group),
                                "corrected_errors": int((extended_correct & ~reference_correct).sum()),
                                "introduced_errors": int((~extended_correct & reference_correct).sum())})
    equal_day = daily.groupby(["scenario", "feature_set"]).balanced_accuracy.agg(days_with_both_classes="count", equal_day_mean_balanced_accuracy="mean").reset_index()
    event_summary = responses.groupby(["scenario", "feature_set", "new_state"]).agg(
        eligible_actions=("event_id", "size"), confirmed_within_5min=("status", lambda values: values.eq("confirmed_3_readings").sum()),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    return {"comparison": comparison, "per_day": daily, "equal_day_summary": equal_day, "door_context": pd.DataFrame(contexts),
            "per_interval": pd.DataFrame(intervals), "per_fold": pd.DataFrame(folds), "event_response": responses,
            "event_summary": event_summary, "paired_differences": pd.DataFrame(differences), "corrections_and_regressions": pd.DataFrame(corrections)}


def write_report(tables, eligibility, destination):
    titles = [("original", "Recorded labels only"), ("plus_recalled_locked", "+ recalled absence"), ("plus_all_likely", "+ all inferred absences")]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for axis, (scenario, title) in zip(axes, titles):
        rows = tables["comparison"][tables["comparison"].scenario.eq(scenario)].set_index("feature_set").loc[[REFERENCE, EXTENDED]]
        positions = np.arange(2)
        axis.bar(positions - 0.18, rows.empty_recall * 100, 0.36, label="Empty recognised", color="#2563eb")
        axis.bar(positions + 0.18, rows.false_empty_fraction_when_occupied * 100, 0.36, label="Occupied wrongly called empty", color="#dc2626")
        axis.set_xticks(positions, ["Existing 5 min", "+ 10/15 min"])
        axis.set_title(title)
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Percent within each true state")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.suptitle("Occupancy history only: matched rows, previously inspected dates", y=1.06)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(destination / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Occupancy history comparison</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style></head><body>",
                "<h1>Occupancy: existing five-minute features versus added ten/fifteen-minute history</h1>",
                "<p>Board 0036 only. Same eight sensors, balanced logistic regression, original eight excluded-day folds, label scenarios and 0.5 threshold. Existing 26 features are retained; only 32 longer trailing change/variability features are added. No sensor selection, calendar, moisture/background additions, other classifier, ensemble, label change or deployment.</p>",
                "<p>All dates have been inspected before: exploratory grouped-day comparison, NOT new independent, chronological or cross-room validation. Unknown periods remain unknown. Both candidates are retrained on identical eligible rows, so any lost history rows cannot silently alter the comparison. Saved scores are uncalibrated occupied scores, not verified confidence.</p>",
                "<p>Blue bars: empty readings correctly recognised (higher is better). Red bars: occupied readings wrongly called empty (lower is better). Their true-state denominators differ. Every numeric CSV/HTML metric is a fraction unless explicitly identified as counts/rates; only the chart uses percentages. Open README.md for interpretation.</p><img src='comparison.png' alt='Empty recall and false-empty rates for both histories across label scenarios'>"]
    sections = [("Eligibility and exclusions", eligibility), ("Matched-cohort results", tables["comparison"]),
                ("Equal-day consistency", tables["equal_day_summary"]), ("Action confirmations", tables["event_summary"]),
                ("Corrections and introduced errors", tables["corrections_and_regressions"]), ("Per-day results", tables["per_day"])]
    for title, table in sections:
        document.extend([f"<h2>{title}</h2><div class='scroll'>", table.round(5).to_html(index=False), "</div>"])
    document.append("<p>Timing uses the unchanged existing five-minute, three-consecutive-reading confirmation rule. Already predicting the target state before an action is not successful detection. Sample-based false-empty runs are not full-day alert reliability. Longer history means up to fifteen minutes of initial continuous context after startup/day/gap reset, NOT a compulsory fifteen-minute delay after every arrival/departure. Old door models/results and new December 5 backup snapshots are untouched and not used as new supervised examples.</p></body></html>")
    (destination / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="One fixed occupancy-history comparison; no new sensors, classifier families, labels or tuning.")
    parser.add_argument("--check-only", action="store_true", help="Validate frozen inputs/features/eligibility only; no fitting or writing.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    frame, events, parent, specifications, prior, label_manifest, invalid, protected = load_frozen()
    eligible = frame[frame.eligible_15min].copy()
    eligibility = []
    for scenario, evidence in SCENARIOS.items():
        full = frame[frame.evidence.isin(evidence)]
        common = eligible[eligible.evidence.isin(evidence)]
        eligibility.append({"scenario": scenario, "original_rows": len(full), "matched_rows": len(common), "excluded_rows": len(full) - len(common),
                            "original_empty_rows": int(full.label.eq(0).sum()), "matched_empty_rows": int(common.label.eq(0).sum()),
                            "original_occupied_rows": int(full.label.eq(1).sum()), "matched_occupied_rows": int(common.label.eq(1).sum())})
    eligibility = pd.DataFrame(eligibility)
    print(eligibility.to_string(index=False), flush=True)
    print(f"Frozen inputs validated: {len(protected)} protected files; feature counts 26 and 58; no added labels/sensors.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy_empty_or_occupied",
                "purpose": "First occupancy follow-up: retain existing five-minute change features and add only ten/fifteen-minute analogues.",
                "model": {"name": "LogisticRegression", "class_weight": "balanced", "C": 1.0, "random_state": 42, "max_iter": 1500,
                          "preprocessing": "training-only median imputation then StandardScaler", "threshold": 0.5, "tie_rule": "occupied only above 0.5"},
                "features": specifications, "measurements": METRICS, "folds": parent["folds"], "scenarios": parent["scenarios"],
                "primary_scenario": "original", "secondary_scenarios": "Existing recalled/likely evidence sensitivity checks, not new labels or selection criteria.",
                "history": "Past/current only, right-closed trailing rolling windows, sample standard deviation ddof=1, reset at UTC day/gap>45sec/invalid packet. Full raw history is constructed before selecting labels. Extended model requires 900 seconds continuous context; baseline originally 300.",
                "comparison": "Retrain both candidates on identical long-history-eligible training/validation rows. Separately reproduce original full-cohort predictions; publish every removed labelled timestamp and state.",
                "selection": "No hyperparameter, sensor, threshold or winner search. Report state recalls/false-empty precision and runs, per-day/equal-day/fold/interval context and unchanged action timing. Review before another step.",
                "source_policy": "Explicitly load only the TWO reading_sources frozen in prepared_v1, not the snapshot-discovery loader. New December 5 backups must not silently change archived training sources.",
                "raw_unique_readings": 135342, "reading_sources": label_manifest["reading_sources"], "invalid_raw_rows": invalid,
                "labelled_union_rows": len(frame), "eligibility": eligibility.to_dict("records"),
                "limitations": "All eighteen dates repeatedly inspected. Grouped-day classifier training can include dates after validation; not prospective, chronological, independent or cross-room evidence. Very few confirmed empty periods; different evidence scenarios are different datasets. No occupancy is inferred for unlabelled nights.",
                "scope_limit": "No door changes, sensor pruning, current-level/lag/slope feature additions, calendar, moisture/background features, new algorithm, ensemble, smoothing or deployment.",
                "sklearn_version": sklearn.__version__, "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    frame[METADATA + ["history_start_utc", "eligible_15min", "exclusion_reason"] + specifications[EXTENDED]].to_csv(DESTINATION / "labeled_features.csv.gz", index=False)
    eligibility.to_csv(DESTINATION / "cohort_eligibility.csv", index=False)
    frame.loc[~frame.eligible_15min, METADATA + ["history_start_utc", "exclusion_reason"]].to_csv(DESTINATION / "excluded_labeled_rows.csv", index=False)
    predictions, full_reference, audit, reproduction = [], [], [], []
    fit_count = 0
    with threadpool_limits(limits=2):
        for scenario, evidence in SCENARIOS.items():
            full = frame[frame.evidence.isin(evidence)].copy()
            common = eligible[eligible.evidence.isin(evidence)].copy()
            full_pieces = []
            for fold, validation_days in enumerate(parent["folds"]):
                full_training, full_validation = full[~full.day.isin(validation_days)], full[full.day.isin(validation_days)]
                training, validation = common[~common.day.isin(validation_days)], common[common.day.isin(validation_days)]
                reference = predict_fold(full_training, full_validation, specifications[REFERENCE])
                fit_count += 1
                reference = reference.assign(fold=fold, scenario=scenario, feature_set=REFERENCE)
                full_pieces.append(reference)
                same_cohort = len(training) == len(full_training) and len(validation) == len(full_validation)
                for feature_set, columns in specifications.items():
                    if feature_set == REFERENCE and same_cohort:
                        piece = reference.copy()
                    else:
                        piece = predict_fold(training, validation, columns)
                        fit_count += 1
                        piece = piece.assign(fold=fold, scenario=scenario, feature_set=feature_set)
                    predictions.append(piece)
                    audit.append({"scenario": scenario, "fold": fold, "feature_set": feature_set, "feature_count": len(columns),
                                  "training_days": sorted(training.day.unique()), "validation_days": sorted(validation.day.unique()),
                                  "training_rows": len(training), "training_empty_rows": int(training.label.eq(0).sum()),
                                  "validation_rows": len(validation), "validation_empty_rows": int(validation.label.eq(0).sum()),
                                  "training_only_scaler_checked": True})
            reproduced = pd.concat(full_pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
            expected = prior[prior.scenario.eq(scenario)].sort_values("timestamp_utc").reset_index(drop=True)
            keys = [*METADATA, "prediction", "fold", "scenario"]
            pd.testing.assert_frame_equal(reproduced[keys], expected[keys], check_dtype=False)
            old_metrics = pd.read_csv(PARENT / "comparison.csv")
            expected_metrics = old_metrics[old_metrics.scenario.eq(scenario) & old_metrics.model.eq("logistic_regression") & old_metrics.feature_set.eq("changes")].iloc[0]
            for name, value in metric_rows(reproduced).items():
                if name in expected_metrics:
                    np.testing.assert_allclose(value, expected_metrics[name], rtol=1e-12, atol=1e-12, equal_nan=True)
            reproduction.append({"scenario": scenario, "rows": len(reproduced), "original_predictions_and_metrics_reproduced": True})
            full_reference.append(reproduced)
            print(f"Completed {scenario}: original predictions reproduced exactly; both histories use matched rows.", flush=True)
    predictions = pd.concat(predictions, ignore_index=True)
    tables = compare_predictions(predictions, events)
    predictions.to_csv(DESTINATION / "out_of_fold_predictions.csv.gz", index=False)
    full_reference = pd.concat(full_reference, ignore_index=True)
    full_reference.to_csv(DESTINATION / "full_cohort_baseline_predictions.csv.gz", index=False)
    full_events, full_metrics = [], []
    for scenario, rows in full_reference.groupby("scenario"):
        rows = rows.sort_values("timestamp_utc").reset_index(drop=True)
        identity = {"scenario": scenario, "feature_set": REFERENCE}
        full_metrics.append({**identity, **metric_rows(rows)})
        full_events.extend({**identity, **row} for row in transition_results(rows, events))
    pd.DataFrame(full_events).to_csv(DESTINATION / "full_cohort_baseline_event_response.csv", index=False)
    pd.DataFrame(full_metrics).to_csv(DESTINATION / "full_cohort_baseline_comparison.csv", index=False)
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    pd.DataFrame(reproduction).to_csv(DESTINATION / "baseline_reproduction.csv", index=False)
    (DESTINATION / "fold_training_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    write_report(tables, eligibility, DESTINATION)
    verify_unchanged(protected)
    checks = {"full_original_baseline_reproduced": True, "baseline_features_match_rebuilt_raw_history": True,
              "classifier_fits": fit_count, "matched_candidate_fold_records": len(audit), "protected_files_unchanged": len(protected),
              "training_only_scaler_checked": True, "models_deployed": False}
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
                "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(tables["comparison"][["scenario", "feature_set", "balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied"]].round(5).to_string(index=False), flush=True)
    print(f"Saved {DESTINATION.relative_to(ROOT)}; originals and door results unchanged.", flush=True)


if __name__ == "__main__":
    main()
