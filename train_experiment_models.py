import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from download_experiment_data import SENSOR_FIELDS
from prepare_experiment_labels import ROOT, checksum, load_readings


SEED = 42
METRICS = ["VOC", "NOx", "BME_T", "BME_H", "SEN_T", "SEN_H", "PM2.5", "PM10"]
TEST_DAYS = ["2026-10-20", "2026-10-24", "2026-11-18", "2026-11-20"]
INSPECTED_DAYS = ["2026-11-02", "2026-11-03", "2026-11-25"]
TARGETS = {"door": {"closed": 0, "open": 1}, "occupancy": {"empty": 0, "occupied": 1}}


def make_features(label_directory):
    label_manifest = json.loads((label_directory / "manifest.json").read_text(encoding="utf-8"))
    for name in ["intervals.csv", "event_audit.csv"]:
        if checksum(label_directory / name) != label_manifest["outputs"][name]:
            raise ValueError(f"Label checksum mismatch: {name}")
    timestamps, records, _, sources = load_readings()
    if sources != label_manifest["reading_sources"]:
        raise ValueError("Archived sources have changed; prepare a new label version before modeling.")
    frame = pd.DataFrame([(timestamp, *records[timestamp]) for timestamp in timestamps], columns=["timestamp_utc", *SENSOR_FIELDS])
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    for metric in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce").astype(float)
    frame["day"] = frame["timestamp_utc"].dt.strftime("%Y-%m-%d")
    all_sen_columns = ["PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx", "SEN_T", "SEN_H"]
    zero_packets = frame[all_sen_columns].apply(pd.to_numeric, errors="coerce").eq(0).all(axis=1)
    invalid = zero_packets | frame[METRICS].isna().any(axis=1)
    invalid |= ~frame["BME_H"].between(0, 100) | ~frame["SEN_H"].between(0, 100)
    invalid |= ~frame["BME_T"].between(-40, 85) | ~frame["SEN_T"].between(-40, 85)
    invalid |= frame[["PM2.5", "PM10"]].lt(0).any(axis=1)
    breaks = frame["timestamp_utc"].diff().dt.total_seconds().gt(45) | frame["day"].ne(frame["day"].shift()) | invalid | invalid.shift(fill_value=True)
    frame["segment"] = breaks.cumsum()
    pieces = []
    current_columns = [f"{metric}__current" for metric in METRICS]
    history_columns = []
    for _, segment in frame.loc[~invalid].groupby("segment", sort=False):
        values = segment.set_index("timestamp_utc")[METRICS]
        features = values.rename(columns={metric: f"{metric}__current" for metric in METRICS})
        for minutes in [1, 5]:
            rolling = values.rolling(f"{minutes}min", min_periods=2)
            for statistic, data in [("mean", rolling.mean()), ("std", rolling.std())]:
                names = {metric: f"{metric}__{statistic}_{minutes}min" for metric in METRICS}
                features = features.join(data.rename(columns=names))
                if not history_columns or len(pieces) == 0:
                    history_columns.extend(name for name in names.values() if name not in history_columns)
        features["history_start_utc"] = segment["timestamp_utc"].iloc[0]
        features["history_ready"] = (features.index - segment["timestamp_utc"].iloc[0]).total_seconds() >= 300
        features["row_id"] = segment.index.to_numpy()
        pieces.append(features.reset_index())
    features = pd.concat(pieces, ignore_index=True).set_index("row_id")
    columns = current_columns + history_columns
    result = frame[["timestamp_utc", "SEQ", "day"]].join(features[[*columns, "history_start_utc", "history_ready"]])
    result["history_ready"] = result["history_ready"].fillna(False).astype(bool)
    intervals = pd.read_csv(label_directory / "intervals.csv", keep_default_na=False)
    events = pd.read_csv(label_directory / "event_audit.csv", dtype="string", keep_default_na=False)
    for target, mapping in TARGETS.items():
        result[f"{target}_label"] = np.nan
        result[f"{target}_interval"] = ""
        for interval in intervals[intervals[f"{target}_candidate"]].to_dict("records"):
            mask = (result["timestamp_utc"] >= pd.Timestamp(interval["start_utc"])) & (result["timestamp_utc"] < pd.Timestamp(interval["end_utc_exclusive"]))
            if result.loc[mask, f"{target}_label"].notna().any():
                raise ValueError("Overlapping target labels.")
            result.loc[mask, f"{target}_label"] = mapping[interval[f"{target}_state"]]
            result.loc[mask, f"{target}_interval"] = interval["interval_id"]
    result = result[result["history_ready"] & result[columns].notna().all(axis=1)].copy()
    assert (result["history_start_utc"].dt.date == result["timestamp_utc"].dt.date).all()
    feature_sets = {"current": current_columns, "current_and_history": columns}
    return result, feature_sets, intervals, events, label_manifest, int(invalid.sum())


def make_pipeline(name):
    if name == "majority_baseline":
        estimator = DummyClassifier(strategy="most_frequent")
    elif name == "logistic_regression":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=1500))])
    elif name == "random_forest":
        estimator = RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=10, class_weight="balanced_subsample", random_state=SEED, n_jobs=2)
    else:
        estimator = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, max_depth=4, l2_regularization=1, early_stopping=False, random_state=SEED)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])


def fit_pipeline(name, values, labels):
    pipeline = make_pipeline(name)
    options = {"model__sample_weight": compute_sample_weight("balanced", labels)} if name == "gradient_boosting" else {}
    pipeline.fit(values, labels, **options)
    return pipeline


def scores(truth, prediction, mapping):
    precision, recall, f1, support = precision_recall_fscore_support(truth, prediction, labels=[0, 1], zero_division=0)
    values = {"accuracy": float(accuracy_score(truth, prediction)), "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)), "macro_f1": float(f1_score(truth, prediction, average="macro", labels=[0,1], zero_division=0))}
    for label, index in mapping.items():
        values.update({f"{label}_precision":float(precision[index]), f"{label}_recall":float(recall[index]), f"{label}_f1":float(f1[index]), f"{label}_support":int(support[index])})
    return values


def validation_folds(development_days):
    folds = [[day] for day in INSPECTED_DAYS]
    for number, day in enumerate(sorted(set(development_days) - set(INSPECTED_DAYS))):
        folds[number % 3].append(day)
    flattened = [day for fold in folds for day in fold]
    if sorted(flattened) != sorted(development_days):
        raise ValueError("Invalid development-day folds.")
    return folds


def event_latencies(target, prediction_frame, intervals):
    output = []
    candidates = intervals[intervals[f"{target}_candidate"] & intervals["experiment_date"].isin(TEST_DAYS)]
    states = TARGETS[target]
    for interval in candidates.to_dict("records"):
        previous = candidates[candidates["end_event_id"] == interval["start_event_id"]]
        if previous.empty or previous.iloc[0][f"{target}_state"] == interval[f"{target}_state"]:
            continue
        anchor = pd.Timestamp(interval["start_utc"])
        end = min(pd.Timestamp(interval["end_utc_exclusive"]), anchor + pd.Timedelta(minutes=5))
        desired = states[interval[f"{target}_state"]]
        before = prediction_frame[(prediction_frame["timestamp_utc"] >= anchor - pd.Timedelta(minutes=1)) & (prediction_frame["timestamp_utc"] < anchor)]
        after = prediction_frame[(prediction_frame["timestamp_utc"] >= anchor) & (prediction_frame["timestamp_utc"] < end)]
        status, delay = "not_detected_within_window", None
        if before.empty:
            status = "no_pre_event_prediction"
        elif int(before.iloc[-1]["prediction"]) == desired:
            status = "already_predicted_new_state_before_action"
        else:
            for offset in range(len(after) - 2):
                run = after.iloc[offset:offset + 3]
                if run["prediction"].eq(desired).all() and run["timestamp_utc"].diff().dt.total_seconds().dropna().le(45).all():
                    status = "detected_with_three_reading_confirmation"
                    delay = (run.iloc[-1]["timestamp_utc"] - anchor).total_seconds()
                    break
        output.append({"target":target, "event_id":interval["start_event_id"], "day":interval["experiment_date"], "new_state":interval[f"{target}_state"], "anchor_utc":interval["start_utc"], "status":status, "confirmation_delay_seconds":delay, "evaluation_window_minutes":(end-anchor).total_seconds()/60})
    return output


def write_report(path, comparison, selected, daily, latency):
    document = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>First classifier trial</title>
<style>body{font:15px/1.5 system-ui,sans-serif;margin:28px;color:#172235;background:#f4f7fb}main{max-width:1500px;margin:auto}section{background:white;padding:22px;margin:20px 0;border:1px solid #dce3ec;border-radius:10px}table{border-collapse:collapse;font-size:13px;width:100%}td,th{border:1px solid #dce3ec;padding:7px;text-align:left}th{background:#edf3fa}.scroll{overflow:auto}.notice{background:#fff8e6;padding:12px}</style></head><body><main><h1>First classifier trial: held-out experiment days</h1>
<p>These results use the existing high-confidence draft labels only. No before/after periods were automatically assumed empty. Predictions are current-state estimates, not forecasts of future occupancy.</p>
<p>Test days: October 20, October 24, November 18 and November 20. They were chosen from the label inventory before fitting. Whole days are excluded from training and validation; histories reset at day boundaries and upload gaps. November 2, 3 and 25 remain development days because their graphs were inspected.</p>
<p>Three development-day folds select the model/feature set by mean balanced accuracy. The chosen candidate is frozen before test results are calculated. Majority baselines and all candidate test results are reported for comparison, not for choosing a winner retrospectively. This is grouped-day evaluation, not a chronological or cross-room deployment test.</p>
<p class="notice">Adjacent 30-second rows are correlated. Test-day counts and class-specific recall matter more than the large number of rows. Occupancy has very few empty test intervals. Model scores are not calibrated probabilities, and these models are not approved for dashboard deployment.</p>
"""
    for target, selected_row in selected.items():
        mapping = TARGETS[target]
        baseline = comparison[(comparison["target"] == target) & (comparison["model"] == "majority_baseline")].iloc[0]
        chosen = comparison[(comparison["target"] == target) & comparison["selected_by_development"]].iloc[0]
        columns = ["model", "feature_set", "cv_balanced_accuracy", "test_accuracy", "test_balanced_accuracy", *[f"test_{name}_recall" for name in mapping], *[f"test_{name}_support" for name in mapping]]
        summary = pd.DataFrame([baseline, chosen])[columns].round(4)
        document += f"<section><h2>{html.escape(target.title())}</h2><p>Selected using development data: {html.escape(selected_row['model'])}, {html.escape(selected_row['feature_set'])}.</p><div class='scroll'>" + summary.to_html(index=False) + "</div></section>"
    document += "<section><h2>All candidate comparisons</h2><p>Balanced accuracy averages recall for the two states; 0.5 means only one state is being recognized. Values are fractions from 0 to 1.</p><div class='scroll'>" + comparison.round(4).to_html(index=False) + "</div></section>"
    document += "<section><h2>Selected models by test day</h2><div class='scroll'>" + daily.round(4).to_html(index=False) + "</div></section>"
    document += "<section><h2>Exploratory event response</h2><p>Only changes bracketed by known labels are assessed. A response requires three consecutive readings in the new state; delay is measured to the third confirming reading. Already predicting the new state before the action is not counted as a successful detection. Windows are at most five minutes. Reading-anchor timing is approximate; this is not proof of five-second response.</p><div class='scroll'>" + latency.to_html(index=False) + "</div></section>"
    document += "<section><h2>Limits and next decisions</h2><p>One room, a small set of days, manual action anchors, limited empty periods, and uncontrolled HVAC restrict generalization. Weak performance is a useful feasibility result; more complex algorithms cannot guarantee that an unmeasured event is observable. Further changes require new development comparisons and fresh prospective test sessions, rather than repeated optimization against these test days.</p></section></main></body></html>"
    path.write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run a small grouped-day classifier feasibility trial.")
    parser.add_argument("--version", default="v1")
    arguments = parser.parse_args()
    if not re.fullmatch(r"v[1-9][0-9]*", arguments.version):
        parser.error("Version must be v1, v2, etc.")
    destination = ROOT / "models" / f"classification_trial_{arguments.version}"
    if destination.exists():
        parser.error("Trial directory exists; choose a new version.")
    label_directory = ROOT / "data/events/prepared_v1"
    frame, feature_sets, intervals, events, label_manifest, invalid_count = make_features(label_directory)
    labeled = frame[frame[["door_label", "occupancy_label"]].notna().any(axis=1)]
    development_days = sorted(set(labeled["day"]) - set(TEST_DAYS))
    folds = validation_folds(development_days)
    assert set(TEST_DAYS).isdisjoint(development_days)
    protocol = {
        "frozen_at_utc":datetime.now(timezone.utc).isoformat(), "seed":SEED,
        "test_days":TEST_DAYS, "development_days":development_days, "validation_folds":folds,
        "already_inspected_development_days":INSPECTED_DAYS,
        "test_selection":"Selected from label availability to cover both states, October/November, and one/two occupants; not a chronological split.",
        "selection_metric":"mean development-fold balanced accuracy", "decision_threshold":0.5,
        "feature_sets":feature_sets, "required_continuous_history_minutes":5,
        "transition_buffer_minutes":0, "classification_targets":TARGETS,
        "label_manifest_sha256":checksum(label_directory / "manifest.json"),
        "script_sha256":checksum(Path(__file__)), "sklearn_version":sklearn.__version__,
        "invalid_sensor_rows_excluded":invalid_count, "data_source_count":len(label_manifest["reading_sources"]),
        "source_limit":"Manual labels are drafts; this is an initial feasibility trial, not a validated production model.",
    }
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    labeled.to_csv(destination / "labeled_features.csv.gz", index=False)
    comparisons, daily_scores, predictions, latency_rows = [], [], [], []
    selected = {}
    with threadpool_limits(limits=2):
        for target, mapping in TARGETS.items():
            data = frame[frame[f"{target}_label"].notna()]
            development = data[~data["day"].isin(TEST_DAYS)]
            test = data[data["day"].isin(TEST_DAYS)]
            if development[f"{target}_label"].nunique() != 2 or test[f"{target}_label"].nunique() != 2:
                raise ValueError(f"Both classes must exist in development and test: {target}")
            print(f"{target}: development {len(development)} rows, test {len(test)} rows", flush=True)
            candidates = []
            for feature_set, columns in feature_sets.items():
                for model_name in ["logistic_regression", "random_forest", "gradient_boosting"]:
                    fold_scores = []
                    for validation_days in folds:
                        training = development[~development["day"].isin(validation_days)]
                        validation = development[development["day"].isin(validation_days)]
                        if training[f"{target}_label"].nunique() != 2 or validation[f"{target}_label"].nunique() != 2:
                            raise ValueError(f"A development fold lacks a class: {target}")
                        model = fit_pipeline(model_name, training[columns], training[f"{target}_label"].astype(int))
                        prediction = model.predict(validation[columns])
                        fold_scores.append(balanced_accuracy_score(validation[f"{target}_label"].astype(int), prediction))
                    candidate = {"target":target, "model":model_name, "feature_set":feature_set, "cv_balanced_accuracy":float(np.mean(fold_scores)), "cv_fold_scores":json.dumps([round(float(value),5) for value in fold_scores])}
                    candidates.append(candidate)
                    print(f"  {model_name}, {feature_set}: development balanced accuracy {candidate['cv_balanced_accuracy']:.3f}", flush=True)
            winner = max(candidates, key=lambda candidate: candidate["cv_balanced_accuracy"])
            selected[target] = {"model":winner["model"], "feature_set":winner["feature_set"]}
            (destination / "selection_before_test.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
            baseline = {"target":target, "model":"majority_baseline", "feature_set":"current", "cv_balanced_accuracy":0.5, "cv_fold_scores":"not used for selection"}
            for candidate in [baseline, *candidates]:
                columns = feature_sets[candidate["feature_set"]]
                model = fit_pipeline(candidate["model"], development[columns], development[f"{target}_label"].astype(int))
                prediction = model.predict(test[columns])
                metrics = scores(test[f"{target}_label"].astype(int), prediction, mapping)
                chosen = candidate is winner
                comparisons.append({**candidate, "selected_by_development":chosen, **{f"test_{key}":value for key,value in metrics.items()}, "test_confusion_matrix":json.dumps(confusion_matrix(test[f"{target}_label"].astype(int),prediction,labels=[0,1]).tolist()), "development_rows":len(development), "test_rows":len(test)})
                if chosen:
                    bundle = {"pipeline":model, "feature_columns":columns, "target":target, "label_mapping":mapping, "protocol":protocol}
                    joblib.dump(bundle, destination / f"{target}_model.joblib")
                    all_test = frame[frame["day"].isin(TEST_DAYS)].copy()
                    all_test["prediction"] = model.predict(all_test[columns])
                    all_test["positive_class_score"] = model.predict_proba(all_test[columns])[:,1]
                    selected_predictions = all_test[["timestamp_utc","SEQ","day",f"{target}_label",f"{target}_interval","prediction","positive_class_score"]].rename(columns={f"{target}_label":"known_label",f"{target}_interval":"interval_id"})
                    selected_predictions.insert(0,"target",target)
                    predictions.append(selected_predictions)
                    latency_rows.extend(event_latencies(target,all_test,intervals))
                    for day, day_rows in test.assign(prediction=prediction).groupby("day"):
                        day_metrics = scores(day_rows[f"{target}_label"].astype(int),day_rows["prediction"],mapping)
                        if day_rows[f"{target}_label"].nunique() != 2:
                            day_metrics["balanced_accuracy"] = None
                        daily_scores.append({"target":target,"day":day,"model":candidate["model"],**day_metrics})
    comparison = pd.DataFrame(comparisons)
    daily = pd.DataFrame(daily_scores)
    latency = pd.DataFrame(latency_rows)
    comparison.to_csv(destination / "model_comparison.csv",index=False)
    daily.to_csv(destination / "per_day_metrics.csv",index=False)
    latency.to_csv(destination / "event_latency.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_csv(destination / "test_predictions.csv.gz",index=False)
    write_report(destination / "index.html",comparison,selected,daily,latency)
    manifest = {"status":"completed_initial_trial", "completed_at_utc":datetime.now(timezone.utc).isoformat(), "selected":selected, "models_deployed":False, "outputs":{path.name:checksum(path) for path in destination.iterdir() if path.is_file()}}
    (destination / "manifest.json").write_text(json.dumps(manifest,indent=2) + "\n",encoding="utf-8")
    print(comparison[comparison["selected_by_development"] | comparison["model"].eq("majority_baseline")][["target","model","feature_set","test_accuracy","test_balanced_accuracy","test_empty_recall","test_occupied_recall","test_closed_recall","test_open_recall"]].to_string(index=False),flush=True)
    print(f"Report: {(destination / 'index.html').relative_to(ROOT)}",flush=True)


if __name__ == "__main__":
    main()
