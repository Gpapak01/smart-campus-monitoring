import argparse
import hashlib
import html
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from compare_door_particle_sets import build_particle_history, prepare_inputs, verify_parent
from compare_door_sensor_selection import action_results, build_long_history
from diagnose_door_model import pure_actions, summarize
from plot_experiment_events import load_inputs
from prepare_experiment_labels import LOCAL_ZONE, ROOT, checksum
from train_experiment_models import fit_pipeline


DESTINATION = ROOT / "models/door_background_models_v1"
FAMILIES = ["logistic_regression", "random_forest", "gradient_boosting", "rbf_svm"]
GROUPS = {"gas": ["VOC", "NOx"], "gas_particles": ["VOC", "NOx", "PM1", "PM2.5", "PM10"]}
CHANNELS = GROUPS["gas_particles"]
HORIZON_SECONDS = 300
LOOKBACK_DAYS = 7
MINIMUM_TRAINING_ROWS = 100
MINIMUM_TRAINING_DAYS = 2
METADATA = ["timestamp_utc", "day", "SEQ", "door_label", "occupancy_count"]
DEVELOPMENT = "development_outer_CV_already_inspected"
BENCHMARK = "original_four_benchmark_days_already_inspected"
NESTED = "nested_training_selected"
REFERENCES = {"gas_only": "frozen_gas", "gas_plus_pm1_pm25_pm10": "frozen_gas_particles",
              "equal_weight_score_blend": "frozen_equal_blend"}


def frame_digest(frame):
    values = pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    return hashlib.sha256(values).hexdigest()


def make_specs():
    specs = {}
    for family in FAMILIES:
        for group, metrics in GROUPS.items():
            for background in [False, True]:
                name = f"{family}__{group}__{'background' if background else 'raw'}"
                specs[name] = {"family": family, "group": group, "metrics": metrics, "background": background}
    return specs


def columns_for(spec, original_columns):
    parent = "gas_only" if spec["group"] == "gas" else "gas_plus_pm1_pm25_pm10"
    columns = list(original_columns[parent])
    if spec["background"]:
        columns += [f"background_error__{metric}" for metric in spec["metrics"]]
    return columns


def clock_features(timestamps):
    local = timestamps.dt.tz_convert(LOCAL_ZONE)
    minutes = local.dt.hour * 60 + local.dt.minute + local.dt.second / 60 + local.dt.microsecond / 60000000
    return pd.DataFrame({"clock_sin": np.sin(2 * np.pi * minutes / 1440),
                         "clock_cos": np.cos(2 * np.pi * minutes / 1440)}, index=timestamps.index)


def forecasting_design(history):
    history = history.sort_index().reset_index()
    history["day"] = history.timestamp_utc.dt.strftime("%Y-%m-%d")
    starts = history.day.ne(history.day.shift()) | history.timestamp_utc.diff().dt.total_seconds().gt(45)
    segments = starts.cumsum()
    times = pd.DatetimeIndex(history.timestamp_utc)
    targets = times - pd.Timedelta(seconds=HORIZON_SECONDS)
    positions = times.searchsorted(targets, side="right") - 1
    origin = history.iloc[np.maximum(positions, 0)].reset_index(drop=True)
    age = (history.timestamp_utc - origin.timestamp_utc).dt.total_seconds()
    valid = (positions >= 0) & age.between(HORIZON_SECONDS, HORIZON_SECONDS + 45)
    valid &= history.day.eq(origin.day) & segments.eq(segments.iloc[np.maximum(positions, 0)].reset_index(drop=True))
    design = history[["timestamp_utc", "day"]].copy().join(clock_features(history.timestamp_utc))
    design["origin_utc"] = origin.timestamp_utc
    design["origin_age_minutes"] = age / 60
    predictors = {}
    for metric in CHANNELS:
        source = [column for column in history if column.startswith(f"long__{metric}__")]
        if len(source) != 13:
            raise ValueError(f"Expected thirteen history features for {metric}.")
        predictors[metric] = ["clock_sin", "clock_cos", "origin_age_minutes"]
        for column in source:
            name = f"origin__{column}"
            design[name] = origin[column].to_numpy()
            predictors[metric].append(name)
        design[f"actual__{metric}"] = history[f"long__{metric}__current"]
        design[f"origin__{metric}"] = origin[f"long__{metric}__current"].to_numpy()
        design[f"delta__{metric}"] = design[f"actual__{metric}"] - design[f"origin__{metric}"]
    numeric = sorted({column for columns in predictors.values() for column in columns})
    numeric += [f"delta__{metric}" for metric in CHANNELS]
    valid &= np.isfinite(design[numeric]).all(axis=1)
    result = design.loc[valid].reset_index(drop=True)
    if not result.origin_utc.le(result.timestamp_utc - pd.Timedelta(seconds=HORIZON_SECONDS)).all():
        raise ValueError("A forecast origin follows its allowed cutoff.")
    return result, predictors


def background_day(design, predictors, day, excluded_days, context):
    start = pd.Timestamp(day, tz="UTC")
    training = design[design.timestamp_utc.ge(start - pd.Timedelta(days=LOOKBACK_DAYS))
                      & design.timestamp_utc.lt(start) & ~design.day.isin(excluded_days)].copy()
    training = training.loc[~training.timestamp_utc.dt.floor("5min").duplicated()]
    prediction = design[design.day.eq(day)].copy()
    audit = {"context": context, "target_day": day, "excluded_days": ";".join(sorted(excluded_days)),
             "training_days": ";".join(sorted(training.day.unique())), "training_rows": len(training),
             "prediction_rows": len(prediction), "earliest_training_target_utc": "", "latest_training_target_utc": ""}
    if len(training) < MINIMUM_TRAINING_ROWS or training.day.nunique() < MINIMUM_TRAINING_DAYS or prediction.empty:
        audit["status"] = "insufficient_prior_history_no_fallback"
        return prediction.iloc[:0], [audit], {}
    if not training.timestamp_utc.lt(start).all() or set(training.day) & set(excluded_days):
        raise ValueError("Future or excluded dates entered forecaster training.")
    audit.update({"status": "fitted", "earliest_training_target_utc": training.timestamp_utc.min().isoformat(),
                  "latest_training_target_utc": training.timestamp_utc.max().isoformat()})
    audits, models = [], {}
    for metric in CHANNELS:
        columns = predictors[metric]
        pipeline = make_pipeline(StandardScaler(), Ridge(alpha=10.0, solver="cholesky"))
        pipeline.fit(training[columns], training[f"delta__{metric}"])
        prediction[f"expected__{metric}"] = prediction[f"origin__{metric}"] + pipeline.predict(prediction[columns])
        prediction[f"background_error__{metric}"] = prediction[f"actual__{metric}"] - prediction[f"expected__{metric}"]
        prediction[f"persistence_error__{metric}"] = prediction[f"actual__{metric}"] - prediction[f"origin__{metric}"]
        audits.append({**audit, "metric": metric, "training_data_sha256": frame_digest(training[["timestamp_utc", *columns, f"delta__{metric}"]])})
        models[(day, metric)] = {"pipeline": pipeline, "feature_columns": columns}
    return prediction, audits, models


def build_contexts(protocol):
    contexts = {}
    benchmark = set(protocol["benchmark_days"])
    for fold, excluded in enumerate(protocol["outer_folds"]):
        training_days = sorted(set(protocol["development_days"]) - set(excluded))
        contexts[f"outer{fold}"] = {"excluded": benchmark | set(excluded), "evaluation_days": excluded}
        for inner in range(3):
            validation = training_days[inner::3]
            contexts[f"outer{fold}_inner{inner}"] = {"excluded": benchmark | set(excluded) | set(validation), "evaluation_days": validation}
    contexts["final"] = {"excluded": benchmark, "evaluation_days": protocol["benchmark_days"]}
    return contexts


def forecast_skill(predictions, context, evaluation_days, scope):
    rows = predictions[predictions.day.isin(evaluation_days)]
    result = []
    for day, daily in rows.groupby("day"):
        for metric in CHANNELS:
            for method in ["background", "persistence"]:
                errors = daily[f"{method}_error__{metric}"]
                result.append({"context": context, "scope": scope, "day": day, "metric": metric,
                               "method": method, "rows": len(daily), "mae": float(errors.abs().mean()),
                               "rmse": float(np.sqrt(np.square(errors).mean())), "mean_error": float(errors.mean())})
    return result


def prepare_background(design, predictors, known, contexts, protocol, destination=None):
    all_days = protocol["development_days"] + protocol["benchmark_days"]
    residuals, audits, skills, saved_forecasts, final_models = {}, [], [], [], {}
    common = set(known.timestamp_utc)
    for context, spec in contexts.items():
        pieces = []
        days = all_days if context == "final" else protocol["development_days"]
        for day in days:
            prediction, audit, models = background_day(design, predictors, day, spec["excluded"], context)
            audits.extend(audit)
            if not prediction.empty:
                pieces.append(prediction)
                if context == "final":
                    final_models.update(models)
        if not pieces:
            raise ValueError(f"No usable background history in {context}.")
        forecasts = pd.concat(pieces, ignore_index=True)
        skills.extend(forecast_skill(forecasts, context, spec["evaluation_days"], "all_valid_day_rows"))
        labelled = forecasts[forecasts.timestamp_utc.isin(known.timestamp_utc)].copy()
        features = [f"background_error__{metric}" for metric in CHANNELS]
        residuals[context] = labelled[["timestamp_utc", *features]]
        context_known = set(known[known.day.isin(days)].timestamp_utc)
        missing = context_known - set(labelled.timestamp_utc)
        common -= missing
        keep = ["timestamp_utc", "origin_utc", "day", "origin_age_minutes"]
        keep += [f"{kind}__{metric}" for metric in CHANNELS for kind in ["actual", "origin", "expected", "background_error", "persistence_error"]]
        saved_forecasts.append(labelled[keep].assign(context=context))
        print(f"Background {context}: {len(labelled)}/{len(context_known)} labelled rows available; excluded dates {len(spec['excluded'])}", flush=True)
    comparable = known[known.timestamp_utc.isin(common)].copy()
    if set(comparable.day) != set(all_days):
        raise ValueError("Background eligibility removes an entire labelled date; review the protocol before training.")
    for context, spec in contexts.items():
        subset = saved_forecasts[list(contexts).index(context)]
        skills.extend(forecast_skill(subset[subset.timestamp_utc.isin(common)], context, spec["evaluation_days"], "matched_labelled_rows"))
    if destination is not None:
        pd.DataFrame(audits).to_csv(destination / "forecaster_training_audit.csv", index=False)
        pd.DataFrame(skills).to_csv(destination / "forecast_metrics_per_day.csv", index=False)
        pd.concat(saved_forecasts, ignore_index=True).to_csv(destination / "labelled_forecasts_by_context.csv.gz", index=False)
        joblib.dump({"models": final_models, "purpose": "Daily earlier-date background snapshots; not an empty-room baseline or live service"}, destination / "background_final_context.joblib")
    return comparable, residuals, pd.DataFrame(skills), pd.DataFrame(audits)


def fit_predict(training, validation, spec, columns):
    if set(training.day) & set(validation.day) or training.door_label.nunique() != 2:
        raise ValueError("Classifier requires two training states and disjoint train/validation dates.")
    labels = training.door_label.astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        if spec["family"] == "rbf_svm":
            pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                                 ("model", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=False, cache_size=256, random_state=42))])
            pipeline.fit(training[columns], labels)
        else:
            pipeline = fit_pipeline(spec["family"], training[columns], labels)
    output = validation[METADATA].copy()
    output["prediction"] = pipeline.predict(validation[columns])
    if spec["family"] == "rbf_svm":
        output["score"] = pipeline.decision_function(validation[columns])
        output["score_kind"] = "svm_decision_margin_not_probability"
        nonzero = output.score.ne(0)
        np.testing.assert_array_equal(output.loc[nonzero, "prediction"], output.loc[nonzero, "score"].gt(0).astype(int))
    else:
        output["score"] = pipeline.predict_proba(validation[columns])[:, 1]
        output["score_kind"] = "uncalibrated_open_probability"
        np.testing.assert_array_equal(output.prediction, output.score.gt(0.5).astype(int))
    return pipeline, output


def rank_candidates(scores, specs, feature_columns):
    ranking = scores.groupby("candidate").balanced_accuracy.mean().reset_index(name="mean_fold_balanced_accuracy")
    if set(ranking.candidate) != set(specs) or not np.isfinite(ranking.mean_fold_balanced_accuracy).all():
        raise ValueError("Every fixed candidate needs finite validation scores.")
    ranking["feature_count"] = ranking.candidate.map(lambda name: len(feature_columns[name]))
    ranking["family_order"] = ranking.candidate.map(lambda name: FAMILIES.index(specs[name]["family"]))
    return ranking.sort_values(["mean_fold_balanced_accuracy", "feature_count", "family_order", "candidate"], ascending=[False, True, True, True])


def frozen_predictions(common):
    parent = ROOT / "models/door_equal_blend_v1"
    manifest = json.loads((parent / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        if checksum(parent / name) != digest:
            raise ValueError(f"Frozen ensemble artifact changed: {name}")
    rows = pd.read_csv(parent / "predictions.csv.gz")
    rows["timestamp_utc"] = pd.to_datetime(rows.timestamp_utc, format="mixed", utc=True)
    rows = rows[rows.candidate.isin(REFERENCES) & rows.timestamp_utc.isin(common.timestamp_utc)].copy()
    rows["candidate"] = rows.candidate.map(REFERENCES)
    rows["cohort"] = np.where(rows.cohort.str.startswith("development"), DEVELOPMENT, BENCHMARK)
    rows["score_kind"] = "uncalibrated_open_probability"
    for name, subset in rows.groupby("candidate"):
        matched = common.merge(subset, on="timestamp_utc", suffixes=("", "_reference"), validate="one_to_one")
        if len(matched) != len(common):
            raise ValueError(f"Missing frozen reference timestamps: {name}")
        for column in ["day", "door_label", "occupancy_count"]:
            np.testing.assert_array_equal(matched[column], matched[f"{column}_reference"])
    if rows.groupby("candidate").size().to_dict() != {name: len(common) for name in REFERENCES.values()}:
        raise ValueError("Frozen reference count mismatch.")
    return rows


def evaluate(common, residuals, specs, columns, protocol, destination):
    pieces, inner_audit, choices = [], [], []
    feature_frames = {context: common.merge(values, on="timestamp_utc", how="inner", validate="one_to_one") for context, values in residuals.items()}
    for fold, excluded in enumerate(protocol["outer_folds"]):
        training_days = sorted(set(protocol["development_days"]) - set(excluded))
        inner_scores = []
        for inner in range(3):
            validation_days = training_days[inner::3]
            frame = feature_frames[f"outer{fold}_inner{inner}"]
            training = frame[frame.day.isin(set(training_days) - set(validation_days))]
            validation = frame[frame.day.isin(validation_days)]
            inner_audit.append({"outer_fold": fold, "inner_fold": inner, "training_days": sorted(training.day.unique()),
                                "validation_days": sorted(validation.day.unique()), "outer_excluded": excluded,
                                "background_excluded": sorted(build_contexts(protocol)[f"outer{fold}_inner{inner}"]["excluded"])})
            for name, spec in specs.items():
                _, predictions = fit_predict(training, validation, spec, columns[name])
                inner_scores.append({"candidate": name, "outer_fold": fold, "inner_fold": inner, **summarize(predictions)})
            print(f"Outer {fold}, inner {inner}: all sixteen fixed candidates evaluated.", flush=True)
        ranking = rank_candidates(pd.DataFrame(inner_scores), specs, columns)
        selected = ranking.iloc[0].candidate
        pd.DataFrame(inner_scores).to_csv(destination / f"inner_scores_fold{fold}.csv", index=False)
        ranking.to_csv(destination / f"inner_ranking_fold{fold}.csv", index=False)
        choices.append({"fold": fold, "selected_candidate": selected, "excluded_days": excluded})
        frame = feature_frames[f"outer{fold}"]
        training, validation = frame[frame.day.isin(training_days)], frame[frame.day.isin(excluded)]
        for name, spec in specs.items():
            _, predictions = fit_predict(training, validation, spec, columns[name])
            predictions = predictions.assign(candidate=name, selected_source=name, fold=fold, cohort=DEVELOPMENT)
            pieces.append(predictions)
            if name == selected:
                pieces.append(predictions.assign(candidate=NESTED))
        print(f"Outer {fold} finished; inner-training choice: {selected}", flush=True)
    outer = pd.concat(pieces, ignore_index=True)
    scores = pd.DataFrame([{"candidate": name, "fold": fold, **summarize(rows)}
                           for (name, fold), rows in outer[outer.candidate.isin(specs)].groupby(["candidate", "fold"])])
    final_ranking = rank_candidates(scores, specs, columns)
    final_name = final_ranking.iloc[0].candidate
    selection = {"outer_choices": choices, "final_training_only_choice": final_name,
                 "chosen_before_benchmark_predictions": True, "benchmark_already_inspected": True,
                 "rule": "Mean-fold balanced accuracy, then fewer inputs, fixed family order, candidate name"}
    final_ranking.to_csv(destination / "final_development_ranking.csv", index=False)
    (destination / "selection_before_benchmark.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    frame = feature_frames["final"]
    training = frame[frame.day.isin(protocol["development_days"])]
    validation = frame[frame.day.isin(protocol["benchmark_days"])]
    for name, spec in specs.items():
        pipeline, predictions = fit_predict(training, validation, spec, columns[name])
        predictions = predictions.assign(candidate=name, selected_source=name, fold=-1, cohort=BENCHMARK)
        pieces.append(predictions)
        if name == final_name:
            pieces.append(predictions.assign(candidate=NESTED))
        joblib.dump({"pipeline": pipeline, "feature_columns": columns[name], "specification": spec,
                     "training_days": protocol["development_days"], "purpose": "Exploratory door classifier component; background construction also required; not deployed"},
                    destination / f"exploratory_{name}.joblib")
    (destination / "nested_fold_audit.json").write_text(json.dumps(inner_audit, indent=2), encoding="utf-8")
    output = pd.concat([*pieces, frozen_predictions(common)], ignore_index=True)
    control = output[output.candidate.eq("frozen_gas")].copy()
    control["candidate"], control["prediction"], control["score"] = "always_closed_control", 0, 0.0
    output = pd.concat([output, control], ignore_index=True)
    if output.duplicated(["candidate", "timestamp_utc"]).any() or not output.groupby("candidate").size().eq(len(common)).all():
        raise ValueError("Prediction rows are not paired and unique.")
    for group, reference in [("gas", "frozen_gas"), ("gas_particles", "frozen_gas_particles")]:
        name = f"logistic_regression__{group}__raw"
        paired = output[output.candidate.eq(name)].merge(output[output.candidate.eq(reference)], on="timestamp_utc", suffixes=("", "_reference"), validate="one_to_one")
        if len(common) == protocol["original_known_rows"]:
            np.testing.assert_array_equal(paired.prediction, paired.prediction_reference)
            np.testing.assert_allclose(paired.score, paired.score_reference, rtol=0, atol=1e-10)
    return output, selection, final_ranking


def make_tables(predictions, intervals, events, specs, destination):
    state_rows, day_rows, action_rows = [], [], []
    actions = pure_actions(intervals, events)
    for (name, cohort), subset in predictions.groupby(["candidate", "cohort"]):
        for scope, rows in [("all_known", subset), ("occupied_known", subset[subset.occupancy_count.gt(0)])]:
            state_rows.append({"candidate": name, "cohort": cohort, "scope": scope, **summarize(rows)})
        day_rows.extend({"candidate": name, "cohort": cohort, "day": day, **summarize(rows)} for day, rows in subset.groupby("day"))
        action_rows.extend({"candidate": name, "cohort": cohort, **row} for row in action_results(subset, actions))
    states, daily, details = pd.DataFrame(state_rows), pd.DataFrame(day_rows), pd.DataFrame(action_rows)
    action_summary = details.groupby(["candidate", "cohort"]).agg(
        actions=("event_id", "size"), within_2min=("confirmed_2min", "sum"), within_5min=("confirmed_5min", "sum"),
        within_10min=("confirmed_10min", "sum"), within_15min=("confirmed_15min", "sum"),
        already_new_before_action=("status", lambda values: values.str.startswith("already").sum()),
        insufficient=("status", lambda values: values.eq("insufficient_predictions").sum())).reset_index()
    equal_day = daily.groupby(["candidate", "cohort"]).agg(
        total_days=("day", "size"), two_state_days=("balanced_accuracy", "count"),
        mean_day_balanced_accuracy=("balanced_accuracy", "mean"), min_day_balanced_accuracy=("balanced_accuracy", "min")).reset_index()
    pairs = []
    for name, spec in specs.items():
        if not spec["background"]:
            continue
        baseline_name = name.replace("__background", "__raw")
        for cohort in [DEVELOPMENT, BENCHMARK]:
            adjusted = states[states.candidate.eq(name) & states.cohort.eq(cohort) & states.scope.eq("all_known")].iloc[0]
            baseline = states[states.candidate.eq(baseline_name) & states.cohort.eq(cohort) & states.scope.eq("all_known")].iloc[0]
            matched = daily[daily.candidate.eq(name) & daily.cohort.eq(cohort)].merge(
                daily[daily.candidate.eq(baseline_name) & daily.cohort.eq(cohort)], on="day", suffixes=("", "_baseline"), validate="one_to_one")
            difference = matched.balanced_accuracy - matched.balanced_accuracy_baseline
            pairs.append({"candidate": name, "baseline": baseline_name, "cohort": cohort,
                          **{f"delta_{metric}": adjusted[metric] - baseline[metric] for metric in ["accuracy", "balanced_accuracy", "open_recall", "closed_recall"]},
                          "two_state_days_better": int(difference.gt(1e-12).sum()), "two_state_days_worse": int(difference.lt(-1e-12).sum()),
                          "two_state_days_tied": int(difference.abs().le(1e-12).sum())})
    comparisons = pd.DataFrame(pairs)
    for name, frame in [("state_metrics", states), ("per_day_metrics", daily), ("action_details", details),
                        ("action_summary", action_summary), ("equal_day_summary", equal_day), ("background_contribution", comparisons)]:
        frame.to_csv(destination / f"{name}.csv", index=False)
    predictions.to_csv(destination / "predictions.csv.gz", index=False)
    return states, daily, action_summary, equal_day, comparisons


def write_report(destination, states, daily, actions, equal_day, comparisons, skills, selection, protocol):
    primary = states[states.scope.eq("all_known")]
    development = primary[primary.cohort.eq(DEVELOPMENT)].copy()
    columns = ["candidate", "accuracy", "balanced_accuracy", "closed_recall", "open_recall",
               "false_open_runs_per_known_state_hour", "false_closed_runs_per_known_state_hour"]
    display = development[development.candidate.isin(protocol["candidates"]) | development.candidate.eq("frozen_equal_blend")].sort_values("candidate")
    figure, axis = plt.subplots(figsize=(13, 9))
    positions = np.arange(len(display))
    axis.barh(positions - 0.18, display.accuracy * 100, height=0.35, label="Accuracy")
    axis.barh(positions + 0.18, display.balanced_accuracy * 100, height=0.35, label="Balanced accuracy")
    axis.set_yticks(positions, display.candidate)
    axis.axvline(50, color="#b91c1c", linestyle="--", linewidth=1)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Percent; reused development dates, not prospective validation")
    axis.set_title("Door-state comparison: fixed algorithms and background conditions")
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination / "development_comparison.png", dpi=140)
    plt.close(figure)
    sections = ["<!doctype html><html><head><meta charset='utf-8'><title>Door background and classifier comparison</title>",
                "<style>body{font:16px/1.5 system-ui;margin:28px;color:#172235}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:5px}.scroll{overflow:auto}img{max-width:100%}</style></head><body>",
                "<h1>Board 0036: fixed door-state comparison</h1>",
                "<p>Sixteen base configurations: four classifier families, two sensor groups, background on/off. Existing frozen gas/particle/blend references and an always-closed control are separate. No occupancy training, new ensemble, weight/threshold search or live deployment.</p>",
                f"<p>Matched cohort: {protocol['matched_known_rows']} of {protocol['original_known_rows']} original labelled readings. All dates already inspected. Fractions in tables; multiply by100 for percentages. Four old benchmark dates are not fresh validation.</p>",
                f"<p>Development-rule final choice, recorded before benchmark predictions: <b>{html.escape(selection['final_training_only_choice'])}</b>. This is not automatically a deployment recommendation. Nested selection is reported separately.</p>",
                "<p>Background: separate per-channel Ridge forecasts of five-minute changes from that channel's earlier fifteen-minute history and local hour. Fit only earlier dates within seven days; outer/inner validation and benchmark dates excluded from fitting. Historical conditions are not verified empty-room truth. Background readiness requires about20continuous minutes after reset, versus15for original history. This is not a20-minute delay after every door action.</p>",
                "<p>SVM uses native SVC.predict decisions and decision margins around0, including its native exact-zero tie behavior; other scores use their ordinary0.5class boundary. No calibration or probability blending is performed. Scores are not interchangeable confidence percentages.</p>",
                "<img src='development_comparison.png' alt='Development accuracy and balanced accuracy for fixed candidates'>"]
    tables = [("Development: all known states", development[columns]),
              ("Four old benchmark dates: descriptive only", primary[primary.cohort.eq(BENCHMARK)][columns]),
              ("Background contribution versus the same classifier/input group", comparisons),
              ("Equal-day scores: only two-state dates define daily balanced accuracy", equal_day),
              ("Action timing: three consecutive readings; interval end or15min cutoff", actions),
              ("Forecast error versus persistence on matched validation readings", skills[skills.scope.eq("matched_labelled_rows")]),
              ("Per-day state results", daily)]
    for title, table in tables:
        sections.extend([f"<h2>{html.escape(title)}</h2><div class='scroll'>", table.round(4).to_html(index=False), "</div>"])
    sections.append("<p>Review open and closed recall, per-day failures, false-state runs and action delay together. Longer history, higher accuracy or a more flexible classifier does not prove a reliable real-world door detector. Repeated exploration can overfit the development process itself.</p></body></html>")
    (destination / "index.html").write_text("\n".join(sections), encoding="utf-8")


def protected_files(parent_hashes):
    paths = {ROOT / name for name in parent_hashes}
    for directory in ["data", "LOST DATA", "models", "KIOS", "dashboard", "dashboard_mockup", "THESIS SUBMISSION"]:
        paths.update(path for path in (ROOT / directory).rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    paths.update(ROOT.glob("*.py"))
    return {str(path.relative_to(ROOT)): checksum(path) for path in sorted(paths) if path.is_file()}


def verify_protected(hashes):
    changed = [name for name, digest in hashes.items() if not (ROOT / name).is_file() or checksum(ROOT / name) != digest]
    if changed:
        raise ValueError(f"Protected files changed: {changed}")


def ensure_new_destination(destination):
    if destination.exists():
        raise FileExistsError(f"Preserving existing results: {destination}")


def main():
    parser = argparse.ArgumentParser(description="Fixed sixteen-candidate background/classifier door comparison; no source overwrites.")
    parser.add_argument("--check-only", action="store_true", help="Validate frozen inputs and causal designs without fitting or writing results.")
    arguments = parser.parse_args()
    if not arguments.check_only:
        ensure_new_destination(DESTINATION)
    parent, parent_protocol, parent_hashes = verify_parent()
    known, original_columns, intervals, events, _, raw_count, lag_error = prepare_inputs(parent, parent_protocol)
    _, readings, _, _ = load_inputs(ROOT / "data/events/prepared_v1")
    history, _, _ = build_long_history(readings)
    particle_history, _ = build_particle_history(readings, "PM1")
    history = history.join(particle_history, how="left", validate="one_to_one")
    design, predictors = forecasting_design(history)
    specs = make_specs()
    columns = {name: columns_for(spec, original_columns) for name, spec in specs.items()}
    if len(specs) != 16 or len(known) != 7148 or raw_count != 135342:
        raise ValueError("Frozen design or cohort changed.")
    print(f"Frozen inputs: {raw_count} unique readings, {len(known)} known-state rows, {len(design)} forecast pairs, sixteen configurations.", flush=True)
    if arguments.check_only:
        print("Check only: no fitting, downloads, result writes or source edits.", flush=True)
        return
    hashes = protected_files(parent_hashes)
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "board_id": "0036", "target": "ongoing_door_state",
        "purpose": "Approved fixed four-family/two-sensor/background-on-off comparison; no new ensemble or occupancy trial",
        "candidates": specs, "feature_columns": columns, "feature_counts": {name: len(values) for name, values in columns.items()},
        "classifiers": {"logistic_regression": "balanced C1 max_iter1500 seed42; median imputer and StandardScaler",
                        "random_forest": "100 trees depth6 min_leaf10 balanced_subsample seed42 n_jobs2; median imputer",
                        "gradient_boosting": "100 iterations15leaves depth4 L2=1 seed42 early_stopping=False; balanced training sample weights; median imputer",
                        "rbf_svm": "RBF C1 gamma=scale class_weight=balanced probability=False seed42; median imputer and StandardScaler"},
        "background": {"family": "separate per-channel StandardScaler+Ridge alpha10 cholesky", "horizon_seconds": HORIZON_SECONDS,
                       "lookback_days": LOOKBACK_DAYS, "minimum_training_rows": MINIMUM_TRAINING_ROWS, "minimum_training_days": MINIMUM_TRAINING_DAYS,
                       "training_thinning": "first valid target per UTC5min bin", "origin_tolerance_seconds": 45,
                       "predictors": predictors, "features_added": "one signed actual-minus-expected current error per included channel",
                       "leakage_guards": "Only earlier dates; inner+outer validation dates and all four benchmarks excluded from fitting. Training-row residuals use only earlier-date forecasts. Each channel forecast uses only its own past values; no gas-to-particle input leakage.",
                       "meaning": "Typical historical behavior, not verified empty-room conditions. Approximately20continuous-minute startup after reset, no extra post-action confirmation delay."},
        "outer_folds": parent_protocol["outer_folds"], "development_days": parent_protocol["development_days"],
        "benchmark_days": parent_protocol["benchmark_days"], "original_known_rows": len(known), "raw_unique_readings": raw_count,
        "selection": "Original mean-fold balanced accuracy; ties fewer features, family order then name. Nested three-fold grouped-day inner selection. Final choice recorded before old-benchmark predictions.",
        "comparison": "Same eligible intersection across all background contexts; both original logistic references refit on this intersection. Frozen gas/particle/blend also evaluated on the same rows. Always-closed control separate.",
        "score_rules": "Unchanged native predict decisions: SVM margins around0 with native exact-zero tie behavior, other open probabilities>0.5. No probabilities/calibration for SVM, no score blending.",
        "limitation": "All eighteen dates repeatedly inspected. Grouped-day classifiers are not chronological, prospective or cross-room validation. Background forecasters are strictly earlier-date. Not a security system or calibrated confidence.",
        "action_rule": "Unchanged three matching readings, gap<=45sec, stop at interval end or15minutes; already-new-before-action is not detection",
        "lag_max_target_error_seconds": lag_error, "protected_sha256": hashes,
        "python_sklearn_version": sklearn.__version__, "script_sha256": checksum(Path(__file__)),
    }
    DESTINATION.mkdir()
    (DESTINATION / "protocol_before_fitting.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    contexts = build_contexts(protocol)
    with threadpool_limits(limits=2):
        common, residuals, skills, audits = prepare_background(design, predictors, known, contexts, protocol, DESTINATION)
        eligibility = known[METADATA].copy()
        eligibility["included"] = eligibility.timestamp_utc.isin(common.timestamp_utc)
        eligibility.to_csv(DESTINATION / "cohort_eligibility.csv", index=False)
        protocol["matched_known_rows"] = len(common)
        protocol["matched_development_rows"] = int(common.day.isin(protocol["development_days"]).sum())
        protocol["matched_benchmark_rows"] = int(common.day.isin(protocol["benchmark_days"]).sum())
        protocol["removed_rows"] = len(known) - len(common)
        (DESTINATION / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        print(f"Matched cohort fixed before classifier fitting: {len(common)} rows; {protocol['removed_rows']} removed.", flush=True)
        predictions, selection, ranking = evaluate(common, residuals, specs, columns, protocol, DESTINATION)
    states, daily, actions, equal_day, comparisons = make_tables(predictions, intervals, events, specs, DESTINATION)
    write_report(DESTINATION, states, daily, actions, equal_day, comparisons, skills, selection, protocol)
    verify_protected(hashes)
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_files_unchanged": True,
                "completed": True, "outputs": {path.name: checksum(path) for path in DESTINATION.iterdir() if path.is_file()}}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(states[states.scope.eq("all_known") & states.cohort.eq(DEVELOPMENT)][["candidate", "accuracy", "balanced_accuracy", "open_recall", "closed_recall"]].round(4).to_string(index=False), flush=True)
    print("Final training-only choice:", selection["final_training_only_choice"], flush=True)
    print("All protected files unchanged. Report:", DESTINATION / "index.html", flush=True)


if __name__ == "__main__":
    main()
