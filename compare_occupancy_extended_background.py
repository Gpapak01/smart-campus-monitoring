import argparse
import hashlib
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
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from compare_door_background_models import clock_features
from compare_occupancy_history import METADATA, build_histories, ensure_new_destination, predict_fold, verify_unchanged
from compare_occupancy_joint_thermal import verified_protocol
from compare_occupancy_moisture import metric_rows
from compare_occupancy_particle_sets import build_particle_history
from compare_occupancy_revisions import SCENARIOS, transition_results
from plot_experiment_events import load_inputs
from prepare_experiment_labels import ROOT, checksum


SOURCE = ROOT / "models/occupancy_classifier_families_v1"
PROTECTION_SOURCE = ROOT / "models/door_joint_thermal_v1"
DESTINATION = ROOT / "models/occupancy_extended_background_v1"
CHANNELS = ["PM1", "BME_T", "SEN_T", "BME_H", "SEN_H"]
REPRESENTATIONS = {"pm1": ["PM1"], "pm1_thermal": CHANNELS}
CLOCK = ["clock_sin", "clock_cos"]
HORIZON_SECONDS = 300
LOOKBACK_DAYS = 7
MINIMUM_TRAINING_ROWS = 100
MINIMUM_TRAINING_DAYS = 2
RIDGE_ALPHA = 10.0


def channel_columns(metric):
    return [f"{metric}__minus_mean_{minutes}min" for minutes in [1, 5]] + [f"{metric}__std_5min"] + [
        f"{metric}__{statistic}_{minutes}min" for minutes in [10, 15] for statistic in ["minus_mean", "std"]]


def build_specifications(parent):
    specifications = {}
    for representation, measurements in REPRESENTATIONS.items():
        reference = f"logistic_regression__{representation}"
        base = parent[reference]["columns"]
        if len(base) != (7 if representation == "pm1" else 37):
            raise ValueError("Exactly the retained seven/37-input representations are required.")
        for mode in ["base", "persistence", "background"]:
            extra = [] if mode == "base" else [f"{mode}_error__{metric}" for metric in measurements]
            specifications[f"{representation}__{mode}"] = {"representation": representation, "mode": mode,
                "measurements": measurements, "columns": [*base, *extra], "feature_count": len(base) + len(extra),
                "reference_candidate": reference}
    specifications["clock_only"] = {"representation": "clock_only", "mode": "clock_only", "measurements": [],
        "columns": CLOCK, "feature_count": 2, "reference_candidate": None}
    return specifications


def build_design(raw):
    base, invalid = build_histories(raw)
    particles = build_particle_history(raw, base, "PM1")
    history = base.merge(particles, on="timestamp_utc", how="inner", validate="one_to_one")
    history = history.merge(raw[["timestamp_utc", *CHANNELS]], on="timestamp_utc", validate="one_to_one")
    history = history[history.history_ready_15min & history["PM1__ready_15min"]].sort_values("timestamp_utc").reset_index(drop=True)
    times = pd.DatetimeIndex(history.timestamp_utc)
    desired = times - pd.Timedelta(seconds=HORIZON_SECONDS)
    positions = times.searchsorted(desired, side="right") - 1
    origin = history.iloc[np.maximum(positions, 0)].reset_index(drop=True)
    age = (history.timestamp_utc - origin.timestamp_utc).dt.total_seconds()
    valid = (positions >= 0) & age.between(HORIZON_SECONDS, HORIZON_SECONDS + 45)
    valid &= history.history_start_utc.eq(origin.history_start_utc)
    valid &= history["PM1__history_start_utc"].eq(origin["PM1__history_start_utc"])
    valid &= history.timestamp_utc.dt.date.eq(origin.timestamp_utc.dt.date)
    design = history[["timestamp_utc", "history_start_utc", "PM1__history_start_utc"]].copy()
    design["day"] = history.timestamp_utc.dt.strftime("%Y-%m-%d")
    design = design.join(clock_features(history.timestamp_utc))
    design["origin_utc"], design["origin_age_minutes"] = origin.timestamp_utc, age / 60
    predictors = {}
    for metric in CHANNELS:
        design[f"origin__{metric}"] = origin[metric]
        design[f"actual__{metric}"] = history[metric]
        design[f"delta__{metric}"] = history[metric] - origin[metric]
        predictors[metric] = [*CLOCK, "origin_age_minutes", f"origin__{metric}"]
        for column in channel_columns(metric):
            name = f"origin__{column}"
            design[name] = origin[column]
            predictors[metric].append(name)
    numeric = sorted({column for columns in predictors.values() for column in columns})
    numeric += [f"delta__{metric}" for metric in CHANNELS]
    valid &= np.isfinite(design[numeric]).all(axis=1)
    design = design[valid].reset_index(drop=True)
    if not design.origin_utc.le(design.timestamp_utc - pd.Timedelta(seconds=HORIZON_SECONDS)).all():
        raise ValueError("Forecast origins must be at least five minutes before outcomes.")
    return design, predictors, history, invalid


def daily_partition(design, day, excluded):
    start = pd.Timestamp(day, tz="UTC")
    training = design[design.timestamp_utc.ge(start - pd.Timedelta(days=LOOKBACK_DAYS))
        & design.timestamp_utc.lt(start) & ~design.day.isin(excluded)].copy()
    training = training.loc[~training.timestamp_utc.dt.floor("5min").duplicated()]
    prediction = design[design.day.eq(day)].copy()
    audit = {"target_day": day, "excluded_days": ";".join(sorted(excluded)), "training_rows": len(training),
        "training_days": ";".join(sorted(training.day.unique())), "prediction_rows": len(prediction),
        "earliest_training_target_utc": "", "latest_training_target_utc": ""}
    if len(training) < MINIMUM_TRAINING_ROWS or training.day.nunique() < MINIMUM_TRAINING_DAYS or prediction.empty:
        audit["status"] = "insufficient_prior_history_no_fallback"
    else:
        if not training.timestamp_utc.lt(start).all() or set(training.day) & set(excluded):
            raise ValueError("Future or excluded dates entered daily forecaster training.")
        audit.update(status="eligible", earliest_training_target_utc=training.timestamp_utc.min().isoformat(),
                     latest_training_target_utc=training.timestamp_utc.max().isoformat())
    return training, prediction, audit


def forecast_day(design, predictors, day, excluded):
    training, prediction, audit = daily_partition(design, day, excluded)
    if audit["status"] != "eligible":
        return prediction.iloc[:0], [audit]
    audits = []
    for metric in CHANNELS:
        columns = predictors[metric]
        pipeline = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA, solver="cholesky"))
        pipeline.fit(training[columns], training[f"delta__{metric}"])
        np.testing.assert_allclose(pipeline.named_steps["standardscaler"].mean_, training[columns].mean(), rtol=1e-12, atol=1e-12)
        prediction[f"expected__{metric}"] = prediction[f"origin__{metric}"] + pipeline.predict(prediction[columns])
        prediction[f"background_error__{metric}"] = prediction[f"actual__{metric}"] - prediction[f"expected__{metric}"]
        prediction[f"persistence_error__{metric}"] = prediction[f"actual__{metric}"] - prediction[f"origin__{metric}"]
        digest = hashlib.sha256(pd.util.hash_pandas_object(training[["timestamp_utc", *columns, f"delta__{metric}"]], index=False).to_numpy().tobytes()).hexdigest()
        audits.append({**audit, "status": "fitted", "metric": metric, "training_data_sha256": digest})
    return prediction, audits


def load_frozen():
    parent, protection = verified_protocol(SOURCE), verified_protocol(PROTECTION_SOURCE)
    protected = dict(protection["source_hashes"])
    protected.update({path.relative_to(ROOT).as_posix(): checksum(path) for path in PROTECTION_SOURCE.iterdir() if path.is_file()})
    for name in [Path(__file__).name, "test_occupancy_extended_background.py"]:
        protected[name] = checksum(ROOT / name)
    verify_unchanged(protected)
    data = pd.read_csv(SOURCE / "labeled_features.csv.gz", float_precision="round_trip")
    data.timestamp_utc = pd.to_datetime(data.timestamp_utc, format="mixed", utc=True)
    data = data.join(clock_features(data.timestamp_utc))
    specifications = build_specifications(parent["candidates"])
    manifest, raw, events, _ = load_inputs(ROOT / "data/events/prepared_v1")
    if len(raw) != 135342 or manifest["reading_sources"] != parent["reading_sources"]:
        raise ValueError("Only the same two explicit frozen raw sources may be used.")
    if len(data) != 7510 or data.timestamp_utc.duplicated().any():
        raise ValueError("All7510 frozen labelled union timestamps must remain.")
    if parent["scenarios"] != {name: sorted(evidence) for name, evidence in SCENARIOS.items()}:
        raise ValueError("The three label-evidence scenarios must remain separate and unchanged.")
    design, predictors, history, invalid = build_design(raw)
    rebuilt = data[METADATA].merge(history, on="timestamp_utc", how="left", validate="one_to_one")
    for column in specifications["pm1_thermal__base"]["columns"]:
        np.testing.assert_allclose(data[column], rebuilt[column], rtol=1e-10, atol=1e-10, err_msg=column)
    if not data.timestamp_utc.isin(design.timestamp_utc).all():
        raise ValueError("Background readiness would remove labelled rows; stop without dropping them or fitting.")
    for excluded in parent["folds"]:
        for day in sorted(data.day.unique()):
            _, _, audit = daily_partition(design, day, set(excluded))
            if audit["status"] != "eligible":
                raise ValueError(f"Insufficient earlier history in frozen context: {audit}")
    previous = pd.read_csv(SOURCE / "out_of_fold_predictions.csv.gz", float_precision="round_trip")
    previous.timestamp_utc = pd.to_datetime(previous.timestamp_utc, format="mixed", utc=True)
    return data, events, parent, specifications, design, predictors, previous, protected, invalid


def forecast_metrics(rows, context, scope):
    output = []
    for day, daily in rows.groupby("day"):
        for metric in CHANNELS:
            for method in ["background", "persistence"]:
                error = daily[f"{method}_error__{metric}"]
                output.append({"context": context, "scope": scope, "day": day, "metric": metric, "method": method,
                    "rows": len(daily), "mae": float(error.abs().mean()), "rmse": float(np.sqrt(np.square(error).mean())),
                    "mean_error": float(error.mean())})
    return output


def prepare_background(data, parent, design, predictors):
    frames, audits, skills, fits = {}, [], [], 0
    keep = ["timestamp_utc", "day", "origin_utc", "origin_age_minutes", *CLOCK]
    keep += [f"{kind}__{metric}" for metric in CHANNELS for kind in ["actual", "origin", "expected", "background_error", "persistence_error"]]
    for fold, excluded in enumerate(parent["folds"]):
        pieces = []
        for day in sorted(data.day.unique()):
            forecast, audit = forecast_day(design, predictors, day, set(excluded))
            if forecast.empty:
                raise ValueError("No fallback or silent cohort loss is allowed.")
            pieces.append(forecast)
            audits.extend({**row, "context": fold} for row in audit)
            fits += len(CHANNELS)
        forecasts = pd.concat(pieces, ignore_index=True)
        evaluation = forecasts[forecasts.day.isin(excluded)]
        skills.extend(forecast_metrics(evaluation, fold, "all_valid_held_out_day_rows"))
        for scenario, evidence in SCENARIOS.items():
            timestamps = data.loc[data.evidence.isin(evidence), "timestamp_utc"]
            skills.extend(forecast_metrics(evaluation[evaluation.timestamp_utc.isin(timestamps)], fold, scenario))
        labelled = forecasts[forecasts.timestamp_utc.isin(data.timestamp_utc)][keep].copy()
        if len(labelled) != len(data) or labelled.timestamp_utc.duplicated().any():
            raise ValueError("Every context must retain the exact labelled union.")
        frames[fold] = labelled
        print(f"Background context {fold + 1}/8: all7510 labelled timestamps retained.", flush=True)
    audit_frame, skill_frame = pd.DataFrame(audits), pd.DataFrame(skills)
    combined = pd.concat([frame.assign(context=fold) for fold, frame in frames.items()], ignore_index=True)
    combined.to_csv(DESTINATION / "labelled_forecasts_by_context.csv.gz", index=False)
    audit_frame.to_csv(DESTINATION / "forecaster_training_audit.csv", index=False)
    skill_frame.to_csv(DESTINATION / "forecast_metrics_per_day.csv", index=False)
    summary = skill_frame.groupby(["scope", "metric", "method"]).apply(lambda rows: pd.Series({
        "rows": int(rows.rows.sum()), "days": rows.day.nunique(), "mae": float(np.average(rows.mae, weights=rows.rows)),
        "rmse": float(np.sqrt(np.average(rows.rmse.pow(2), weights=rows.rows))),
        "mean_error": float(np.average(rows.mean_error, weights=rows.rows))}), include_groups=False).reset_index()
    summary.to_csv(DESTINATION / "forecast_summary.csv", index=False)
    return frames, fits, summary


def build_tables(predictions, events):
    pooled, days, folds, contexts, intervals, actions = [], [], [], [], [], []
    for (scenario, candidate), rows in predictions.groupby(["scenario", "candidate"]):
        rows = rows.sort_values("timestamp_utc")
        if rows.timestamp_utc.duplicated().any():
            raise ValueError("Each candidate must have one excluded-day prediction per timestamp.")
        identity = {"scenario": scenario, "candidate": candidate}
        pooled.append({**identity, **metric_rows(rows)})
        for key, destination, column in [("day", days, "day"), ("fold", folds, "fold"), ("door_context", contexts, "door_context")]:
            for value, subset in rows.groupby(key):
                destination.append({**identity, column: value, **metric_rows(subset)})
        for interval, subset in rows.groupby("interval"):
            intervals.append({**identity, "interval": interval, "day": subset.day.iloc[0], "evidence": subset.evidence.iloc[0],
                "rows": len(subset), "state": "occupied" if subset.label.iloc[0] else "empty",
                "correct_fraction": float(subset.prediction.eq(subset.label).mean())})
        actions.extend({**identity, **row} for row in transition_results(rows, events))
    pooled, days, actions = pd.DataFrame(pooled), pd.DataFrame(days), pd.DataFrame(actions)
    equal_day = days.groupby(["scenario", "candidate"]).balanced_accuracy.agg(days_with_both_classes="count", equal_day_mean_balanced_accuracy="mean").reset_index()
    action_summary = actions.groupby(["scenario", "candidate", "new_state"]).agg(eligible_actions=("event_id", "size"),
        confirmed_within_5min=("status", lambda values: values.eq("confirmed_3_readings").sum()),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum())).reset_index()
    differences, corrections = [], []
    for representation in REPRESENTATIONS:
        pairs = [(f"{representation}__background", f"{representation}__base"),
                 (f"{representation}__background", f"{representation}__persistence"),
                 (f"{representation}__persistence", f"{representation}__base"), ("clock_only", f"{representation}__base")]
        for candidate, reference in pairs:
            for scenario in SCENARIOS:
                current = predictions[predictions.candidate.eq(candidate) & predictions.scenario.eq(scenario)]
                previous = predictions[predictions.candidate.eq(reference) & predictions.scenario.eq(scenario)]
                paired = current.merge(previous, on=[*METADATA, "scenario", "fold"], suffixes=("_candidate", "_reference"), validate="one_to_one")
                if len(paired) != len(current) or len(paired) != len(previous):
                    raise ValueError("Every paired contrast must retain exactly matching labels/rows.")
                current_score = pooled[pooled.scenario.eq(scenario) & pooled.candidate.eq(candidate)].iloc[0]
                old_score = pooled[pooled.scenario.eq(scenario) & pooled.candidate.eq(reference)].iloc[0]
                differences.append({"scenario": scenario, "candidate": candidate, "reference": reference,
                    **{f"{metric}_difference": current_score[metric] - old_score[metric] for metric in
                       ["balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied", "false_empty_runs_per_occupied_hour"]}})
                for state, group in [("all", paired), ("empty", paired[paired.label.eq(0)]), ("occupied", paired[paired.label.eq(1)])]:
                    correct, before = group.prediction_candidate.eq(group.label), group.prediction_reference.eq(group.label)
                    corrections.append({"scenario": scenario, "candidate": candidate, "reference": reference, "state": state,
                        "rows": len(group), "corrected_errors": int((correct & ~before).sum()), "introduced_errors": int((~correct & before).sum())})
    return {"comparison": pooled, "per_day": days, "per_fold": pd.DataFrame(folds), "door_context": pd.DataFrame(contexts),
        "per_interval": pd.DataFrame(intervals), "equal_day_summary": equal_day, "event_response": actions,
        "event_summary": action_summary, "paired_differences": pd.DataFrame(differences), "corrections_and_regressions": pd.DataFrame(corrections)}


def write_report(tables, specifications, forecast_summary):
    names = list(specifications)
    labels = [name.replace("pm1_thermal", "PM1 + T + H").replace("pm1", "PM1").replace("__", " | ").replace("_", " ") for name in names]
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for axis, metric, title, palette in zip(axes, ["balanced_accuracy", "false_empty_fraction_when_occupied"],
            ["Balanced accuracy: higher is better", "Occupied wrongly called empty: lower is better"], ["viridis", "viridis_r"]):
        matrix = tables["comparison"].pivot(index="candidate", columns="scenario", values=metric).reindex(index=names, columns=list(SCENARIOS)) * 100
        picture = axis.imshow(matrix.to_numpy(), vmin=0, vmax=100, cmap=palette, aspect="auto")
        axis.set_yticks(range(len(names)), labels)
        axis.set_xticks(range(3), ["Original", "+ recalled", "+ all likely"])
        axis.set_title(title, fontsize=11)
        for row in range(len(names)):
            for column in range(3):
                value = matrix.iloc[row, column]
                colour = picture.cmap(picture.norm(value))
                luminance = sum(weight * component for weight, component in zip([0.2126, 0.7152, 0.0722], colour[:3]))
                axis.text(column, row, f"{value:.1f}%", ha="center", va="center", color="black" if luminance > 0.5 else "white")
        figure.colorbar(picture, ax=axis, shrink=0.8)
    figure.suptitle("Occupancy: fixed background/persistence controls, already inspected dates")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(DESTINATION / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    document = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Occupancy extended background check</title>",
        "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow:auto}img{max-width:100%}</style><body>",
        "<h1>Occupancy: learned background versus simple change</h1>",
        "<p>Fixed extended PM1 and PM1+temperature+humidity, same balanced logistic classifier, labels,7510-row union and eight date folds. Add one error per retained measurement: actual minus a five-minute-earlier forecast, or actual minus its earlier value (persistence). Separate two-input local-time-only control. Seven predeclared conditions; no weekday, family, threshold, smoothing, ensemble or selection search.</p>",
        "<p>Daily Ridge forecasts use each channel's own earlier current/seven history inputs,known time phase and origin age;fit only on preceding seven days,excluding outer validation dates. Classifier training-day errors are also past-only and outer-excluded. Unknown periods are not assumed empty;the forecast models ambient behaviour,not a confirmed empty room. All labelled rows retained;the two original controls must reproduce.</p>",
        "<p>All dates repeatedly inspected: exploratory,not prospective/chronological/cross-room validation. Different evidence scenarios refit different labelled datasets. Time-only is a schedule diagnostic,not proof that all timing effects are eliminated. Tables show fractions;chart percentages. Approximately20minutes startup readiness,not an event delay. No predictor is deployed.</p><img src='comparison.png' alt='Fixed occupancy background,persistence and clock controls'>"]
    for name, table in [("State comparison", tables["comparison"]), ("Equal-day consistency", tables["equal_day_summary"]),
            ("Action confirmations", tables["event_summary"]), ("Matched contrasts", tables["paired_differences"]),
            ("Forecast versus persistence", forecast_summary), ("Per day", tables["per_day"])]:
        document.extend([f"<h2>{name}</h2><div class='scroll'>", table.round(5).to_html(index=False), "</div>"])
    document.append("<p>See README.md for interpretation. A lower forecast MAE does not automatically improve occupancy classification. No automatic ensemble or next tuning stage follows.</p></body></html>")
    (DESTINATION / "index.html").write_text("\n".join(document), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="One fixed extended occupancy background/persistence comparison with time-only control.")
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    data, events, parent, specifications, design, predictors, previous, protected, invalid = load_frozen()
    print(f"Validated seven fixed conditions,all7510 labelled rows,8forecast contexts/24classifier partitions,{len(protected)} protected entries.", flush=True)
    if arguments.check_only:
        return
    DESTINATION.mkdir()
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "occupancy_empty_or_occupied",
        "candidates": specifications, "candidate_count": 7, "channels": CHANNELS, "predictors": predictors,
        "forecaster": {"family": "StandardScaler plus Ridge", "alpha": RIDGE_ALPHA, "solver": "cholesky", "horizon_seconds": HORIZON_SECONDS,
            "lookback_days": LOOKBACK_DAYS, "minimum_training_rows": MINIMUM_TRAINING_ROWS, "minimum_training_days": MINIMUM_TRAINING_DAYS,
            "training_thinning": "First eligible target per five-minute UTC bucket;outcome strictly before target-day start;all outer validation dates excluded."},
        "classifier": "Unchanged balanced LogisticRegression C1,max_iter1500,seed42,training-only imputer/scaler,occupied score>0.5,tieempty.",
        "folds": parent["folds"], "fold_partitions": parent["fold_partitions"], "scenarios": parent["scenarios"],
        "reading_sources": parent["reading_sources"], "raw_unique_readings": parent["raw_unique_readings"],
        "labelled_union_rows": len(data), "excluded_labelled_rows": 0, "invalid_raw_packets": invalid,
        "background_contexts": "One per original outer date fold,shared across label scenarios. Daily models for all18labelled dates exclude that fold's validation days even when generating classifier training features. Earlier own-day observations may enter forecast-origin inputs,not model fitting.",
        "controls": "Two exactly reproduced baselines;two equal-size persistence-change additions;one local clock-sin/cos-only classifier. No weekday. No clock directly appended to sensor classifiers except indirectly through learned expected changes.",
        "comparison": "Retain the same37 baseline sensor inputs in ordered subsets;append one contemporaneously available residual per represented measurement. No rolling-residual expansion,new labels,scope-dependent eligibility or class-specific normal baseline.",
        "selection": "None:predeclared paired contrasts,no inner search,nested selector,hyperparameter tuning or new ensemble.",
        "scope_limit": "No RF/boosting/SVM,additional particle/gas/pressure features,threshold,smoothing,ensemble,door fitting or deployment.",
        "limitation": "Repeatedly inspected exploratory date folds,not independent,prospective,chronological or cross-room validation. Ambient forecasting includes unknown occupancy;time-only does not rule out schedule interactions;forecast skill does not establish a causal human effect.",
        "source_hashes": protected, "script_sha256": checksum(Path(__file__))}
    (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    data.to_csv(DESTINATION / "labeled_features.csv.gz", index=False)
    with threadpool_limits(limits=2):
        contexts, forecaster_fits, forecast_summary = prepare_background(data, parent, design, predictors)
        pieces, classifier_fits = [], 0
        for partition in parent["fold_partitions"]:
            scenario, fold = partition["scenario"], partition["outer_fold"]
            residuals = contexts[fold][["timestamp_utc", *[f"{method}_error__{metric}" for method in ["background", "persistence"] for metric in CHANNELS]]]
            rows = data[data.evidence.isin(SCENARIOS[scenario])].merge(residuals, on="timestamp_utc", validate="one_to_one")
            training = rows[rows.day.isin(partition["outer_training_days"])]
            validation = rows[rows.day.isin(partition["outer_validation_days"])]
            if len(training) != partition["training_rows"] or len(validation) != partition["validation_rows"]:
                raise ValueError("Background features changed original classifier row counts.")
            for candidate, spec in specifications.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    predictions = predict_fold(training, validation, spec["columns"])
                classifier_fits += 1
                pieces.append(predictions.assign(scenario=scenario, fold=fold, candidate=candidate))
            print(f"Classifiers completed {scenario},fold {fold + 1}/8.", flush=True)
    predictions = pd.concat(pieces, ignore_index=True)
    reproduced = 0
    for representation in REPRESENTATIONS:
        current = predictions[predictions.candidate.eq(f"{representation}__base")].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        reference = previous[previous.candidate.eq(f"logistic_regression__{representation}")].sort_values(["scenario", "timestamp_utc"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(current[[*METADATA, "scenario", "fold", "prediction"]], reference[[*METADATA, "scenario", "fold", "prediction"]], check_dtype=False)
        np.testing.assert_allclose(current.occupied_score_uncalibrated, reference.occupied_score_uncalibrated, rtol=1e-12, atol=1e-12)
        reproduced += len(current)
    if classifier_fits != 168 or forecaster_fits != 720 or len(predictions) != 153566:
        raise ValueError("Only168 fixed classifier fits,720 daily/channel forecasters and153566 predictions are permitted.")
    tables = build_tables(predictions, events)
    predictions.to_csv(DESTINATION / "out_of_fold_predictions.csv.gz", index=False)
    for name, table in tables.items():
        table.to_csv(DESTINATION / f"{name}.csv", index=False)
    write_report(tables, specifications, forecast_summary)
    verify_unchanged(protected)
    checks = {"classifier_fits": classifier_fits, "forecaster_fits": forecaster_fits, "outer_partitions": 24, "inner_fits": 0,
        "refitted_reference_predictions_reproduced": reproduced, "same_labelled_rows": len(data), "excluded_labelled_rows": 0,
        "all_training_and_validation_rows_have_forecast_context": True, "daily_training_strictly_prior_and_outer_excluded": True,
        "training_only_classifier_and_forecaster_scalers_checked": True, "protected_entries_unchanged": len(protected),
        "models_deployed": False, "new_ensemble": False}
    (DESTINATION / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {"status": "complete_exploratory_comparison", "models_deployed": False,
        "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(tables["comparison"][["scenario", "candidate", "balanced_accuracy", "empty_recall", "false_empty_fraction_when_occupied"]].round(5).to_string(index=False), flush=True)
    print("One fixed occupancy background comparison complete;all prior door/occupancy results preserved.", flush=True)


if __name__ == "__main__":
    main()
