import html
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from review_dashboard_indicators import END, ROOT, SOURCES, START, ZONE, digest, five_minute, merge_sources, minute_frame, protected_hashes, read_frame


matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT = ROOT / "models/environment_forecast_v1"
INDICATORS = ROOT / "reports/indicator_feasibility_v1"
TRAIN_END = pd.Timestamp("2026-11-19", tz=ZONE)
VALIDATION_END = pd.Timestamp("2026-11-23", tz=ZONE)
HORIZON_MINUTES = 15
TARGETS = ["VOC", "SEN_T"]
CANDIDATES = ["persistence", "ridge", "boosting"]
FEATURES = ["level_1m", "mean_5m", "mean_15m", "mean_30m", "std_5m", "std_15m", "std_30m",
            "difference_5m", "difference_15m", "difference_30m", "range_30m", "target_hour_sin", "target_hour_cos"]


def all_protected():
    result = protected_hashes()
    manifest = json.loads((INDICATORS / "manifest.json").read_text(encoding="utf-8"))
    result.update({f"reports/indicator_feasibility_v1/{name}": checksum for name, checksum in manifest["outputs"].items()})
    for path in [INDICATORS / "manifest.json", ROOT / "review_dashboard_indicators.py", ROOT / "test_dashboard_indicators.py", ROOT / "verify_indicator_feasibility.py"]:
        result[str(path.relative_to(ROOT)).replace("\\", "/")] = digest(path)
    for name, checksum in result.items():
        assert digest(ROOT / name) == checksum, name
    return result


def build_examples(frame, metric):
    signal = frame[metric]
    smooth = five_minute(frame, metric)
    features = pd.DataFrame(index=frame.index)
    features["level_1m"] = signal
    for window in [5, 15, 30]:
        features[f"mean_{window}m"] = signal.rolling(window, min_periods=window).mean()
        features[f"std_{window}m"] = signal.rolling(window, min_periods=window).std(ddof=1)
        features[f"difference_{window}m"] = signal - signal.shift(window)
    features["range_30m"] = signal.rolling(30, min_periods=30).max() - signal.rolling(30, min_periods=30).min()
    target_time = frame.index + pd.Timedelta(minutes=HORIZON_MINUTES)
    hour = target_time.hour + target_time.minute / 60
    features["target_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["target_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    history_ready = signal.notna().rolling(31, min_periods=31).sum().eq(31)
    history_ready &= frame[f"n_{metric}"].rolling(31, min_periods=31).sum().ge(56)
    outcome_ready = signal.notna().rolling(16, min_periods=16).sum().shift(-HORIZON_MINUTES).eq(16)
    outcome_ready &= frame[f"n_{metric}"].rolling(16, min_periods=16).sum().shift(-HORIZON_MINUTES).ge(29)
    examples = features[FEATURES].copy()
    examples["current"] = smooth
    examples["actual"] = smooth.shift(-HORIZON_MINUTES)
    examples["origin_utc"] = frame.index.tz_convert("UTC")
    examples["target_utc"] = target_time.tz_convert("UTC")
    examples["origin_local"] = frame.index
    examples["actual_delta"] = examples.actual - examples.current
    valid = history_ready & outcome_ready & examples[FEATURES + ["current", "actual"]].notna().all(axis=1)
    examples = examples.loc[valid].copy()
    examples.index.name = "origin_local_index"
    return examples


def training_rows(examples, cutoff):
    eligible = examples.origin_utc.ge(START) & examples.target_utc.le(cutoff) & examples.origin_utc.lt(cutoff)
    thinned = examples.origin_utc.dt.minute.mod(5).eq(0)
    return examples.loc[eligible & thinned].copy()


def evaluation_rows(examples, stage):
    start, end = (TRAIN_END, VALIDATION_END) if stage == "validation" else (VALIDATION_END, END)
    return examples.loc[examples.origin_utc.ge(start) & examples.target_utc.le(end)].copy()


def fit_model(training, candidate):
    if candidate == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=10, solver="cholesky"))
    elif candidate == "boosting":
        model = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.1, max_iter=100,
                                              max_leaf_nodes=15, max_depth=4, min_samples_leaf=20,
                                              l2_regularization=1, early_stopping=False, random_state=42)
    else:
        raise ValueError(candidate)
    with threadpool_limits(limits=2):
        model.fit(training[FEATURES], training.actual_delta)
    if candidate == "ridge":
        np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, training[FEATURES].mean().to_numpy(), rtol=0, atol=1e-10)
        assert model.named_steps["ridge"].alpha == 10
    else:
        assert model.n_iter_ == 100 and not model.do_early_stopping_
    return model


def forecast(model, evaluation, metric):
    with threadpool_limits(limits=2):
        unconstrained = evaluation.current.to_numpy() + model.predict(evaluation[FEATURES])
    limits = (1, 500) if metric == "VOC" else (-20, 80)
    return np.clip(unconstrained, *limits), unconstrained


def error_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    residual = predicted - actual
    return {"rows": len(actual), "mae": float(np.abs(residual).mean()), "rmse": float(np.sqrt(np.square(residual).mean())),
            "bias": float(residual.mean()), "p90_absolute_error": float(np.quantile(np.abs(residual), 0.9))}


def select_candidate(scores):
    ranking = scores.copy()
    ranking["order"] = ranking.candidate.map({name: index for index, name in enumerate(CANDIDATES)})
    ranking = ranking.sort_values(["mae", "order"])
    minimum = ranking.mae.min()
    return ranking[ranking.mae.le(minimum + 1e-12)].sort_values("order").iloc[0].candidate


def numeric_tables(predictions):
    metrics = []
    per_day = []
    for (board, metric, stage), group in predictions.groupby(["board_id", "metric", "stage"], sort=True):
        baseline_mae = error_metrics(group.actual, group.persistence)["mae"]
        dates = pd.to_datetime(group.origin_utc, utc=True).dt.tz_convert(ZONE).dt.strftime("%Y-%m-%d")
        for candidate in CANDIDATES:
            values = error_metrics(group.actual, group[candidate])
            metrics.append({"board_id": board, "metric": metric, "stage": stage, "candidate": candidate, **values,
                            "mae_skill_vs_persistence": 1 - values["mae"] / baseline_mae if baseline_mae else np.nan})
            for date in dates.unique():
                chosen = group.loc[dates.eq(date)]
                per_day.append({"board_id": board, "metric": metric, "stage": stage, "date_local": date,
                                "candidate": candidate, **error_metrics(chosen.actual, chosen[candidate])})
    daily = pd.DataFrame(per_day)
    daily_baseline = daily[daily.candidate.eq("persistence")][["board_id", "metric", "stage", "date_local", "mae"]].rename(columns={"mae": "persistence_mae"})
    daily = daily.merge(daily_baseline, on=["board_id", "metric", "stage", "date_local"], validate="many_to_one")
    daily["mae_improvement"] = daily.persistence_mae - daily.mae
    return pd.DataFrame(metrics), daily


def endpoint_counts(group, metric, candidate):
    if metric == "VOC":
        definitions = [("VOC_recovery_at_horizon", group.current_status.eq(1) & group.current.gt(130), group.actual.le(130), group[candidate].le(130)),
                       ("VOC_high_at_horizon", group.current_status.eq(1) & group.current.gt(150), group.actual.gt(150), group[candidate].gt(150))]
    else:
        definitions = [("warm_at_horizon_illustrative", group.current_warm_status.eq(0) & group.current.le(26), group.actual.gt(26), group[candidate].gt(26)),
                       ("cool_at_horizon_illustrative", group.current_cool_status.eq(0) & group.current.ge(20), group.actual.lt(20), group[candidate].lt(20))]
    records = []
    for name, scope, truth, predicted in definitions:
        true_positive = int((scope & truth & predicted).sum())
        false_positive = int((scope & ~truth & predicted).sum())
        false_negative = int((scope & truth & ~predicted).sum())
        true_negative = int((scope & ~truth & ~predicted).sum())
        records.append({"question": name, "eligible_origins": int(scope.sum()), "positive_origins": int((scope & truth).sum()),
                        "true_positive": true_positive, "false_positive": false_positive, "false_negative": false_negative, "true_negative": true_negative,
                        "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else np.nan,
                        "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else np.nan,
                        "false_positive_fraction": false_positive / (false_positive + true_negative) if false_positive + true_negative else np.nan})
    return records


def warning_times(times, flags):
    times = pd.DatetimeIndex(times)
    flags = np.asarray(flags, dtype=bool)
    warnings = []
    consecutive = 0
    for position, flag in enumerate(flags):
        continuous = position > 0 and times[position] - times[position - 1] == pd.Timedelta(minutes=1)
        consecutive = consecutive + 1 if flag and continuous else int(flag)
        if consecutive == 3:
            warnings.append(times[position])
    return warnings


def reference_events(episodes, board, kind):
    if kind == "VOC_recovery":
        chosen = episodes[(episodes.dataset == "recent") & (episodes.board_id == board) & episodes.rule.eq("VOC_relative_response") & episodes.ending.eq("recovered")]
        return [{"reference_id": f"VOC_recovery_{index}", "time": pd.Timestamp(row.end_utc_exclusive) - pd.Timedelta(minutes=4),
                 "confirmed": pd.Timestamp(row.end_utc_exclusive)} for index, row in chosen.iterrows()]
    rule = "SEN_T_warm_illustrative" if kind == "warm" else "SEN_T_cool_illustrative"
    chosen = episodes[(episodes.dataset == "recent") & (episodes.board_id == board) & episodes.rule.eq(rule)]
    return [{"reference_id": f"{kind}_{index}", "time": pd.Timestamp(row.start_utc), "confirmed": pd.Timestamp(row.confirmed_utc)} for index, row in chosen.iterrows()]


def action_tables(predictions, episodes):
    summaries = []
    warnings = []
    events = []
    endpoints = []
    for (board, metric, stage), group in predictions.groupby(["board_id", "metric", "stage"], sort=True):
        phase_start, phase_end = (TRAIN_END, VALIDATION_END) if stage == "validation" else (VALIDATION_END, END)
        phase_end = phase_end.tz_convert("UTC")
        kinds = ["VOC_recovery"] if metric == "VOC" else ["warm", "cool"]
        for candidate in CANDIDATES:
            endpoints.extend({"board_id": board, "metric": metric, "stage": stage, "candidate": candidate, **record} for record in endpoint_counts(group, metric, candidate))
            for kind in kinds:
                extension = 4 if kind == "VOC_recovery" else 14
                scoped = group[group.origin_utc + pd.Timedelta(minutes=HORIZON_MINUTES + extension) <= phase_end].copy()
                if kind == "VOC_recovery":
                    enabled = scoped.current_status.eq(1) & scoped.current.gt(130)
                    flags = enabled & scoped[candidate].le(130)
                elif kind == "warm":
                    enabled = scoped.current_warm_status.eq(0) & scoped.current.le(26)
                    flags = enabled & scoped[candidate].gt(26)
                else:
                    enabled = scoped.current_cool_status.eq(0) & scoped.current.ge(20)
                    flags = enabled & scoped[candidate].lt(20)
                emitted = warning_times(scoped.origin_utc, flags)
                references = [record for record in reference_events(episodes, board, kind) if record["time"] >= phase_start and record["confirmed"] <= phase_end]
                available = set(scoped.origin_utc)
                assessable = []
                for record in references:
                    preceding = pd.date_range(record["time"] - pd.Timedelta(minutes=15), record["time"] - pd.Timedelta(minutes=1), freq="1min")
                    eligible = all(timestamp in available for timestamp in preceding)
                    assessable.append((record, eligible))
                supported = 0
                for emitted_at in emitted:
                    matches = [record for record in references if pd.Timedelta(0) < record["time"] - emitted_at <= pd.Timedelta(minutes=15)]
                    matched = min(matches, key=lambda record: record["time"]) if matches else None
                    supported += int(matched is not None)
                    warnings.append({"board_id": board, "metric": metric, "stage": stage, "candidate": candidate, "kind": kind,
                                     "warning_utc": emitted_at.isoformat(), "warning_local": emitted_at.tz_convert(ZONE).isoformat(),
                                     "supported_by_sustained_event": matched is not None, "reference_id": matched["reference_id"] if matched else "",
                                     "lead_minutes": (matched["time"] - emitted_at).total_seconds() / 60 if matched else np.nan})
                hits = []
                for record, eligible in assessable:
                    matching = [time for time in emitted if pd.Timedelta(0) < record["time"] - time <= pd.Timedelta(minutes=15)]
                    hit = eligible and bool(matching)
                    lead = max((record["time"] - time).total_seconds() / 60 for time in matching) if hit else np.nan
                    if eligible:
                        hits.append(hit)
                    events.append({"board_id": board, "metric": metric, "stage": stage, "candidate": candidate, "kind": kind,
                                   "reference_id": record["reference_id"], "event_utc": record["time"].isoformat(), "confirmed_utc": record["confirmed"].isoformat(),
                                   "evaluable": eligible, "early_warning": hit, "best_lead_minutes": lead})
                summaries.append({"board_id": board, "metric": metric, "stage": stage, "candidate": candidate, "kind": kind,
                                  "eligible_origin_minutes": int(enabled.sum()), "warning_runs": len(emitted), "supported_warning_runs": supported,
                                  "unsupported_warning_runs": len(emitted) - supported, "reference_events": len(references),
                                  "evaluable_reference_events": len(hits), "events_with_early_warning": sum(hits),
                                  "warning_run_precision": supported / len(emitted) if emitted else np.nan,
                                  "event_recall": sum(hits) / len(hits) if hits else np.nan})
    warning_columns = ["board_id", "metric", "stage", "candidate", "kind", "warning_utc", "warning_local", "supported_by_sustained_event", "reference_id", "lead_minutes"]
    return pd.DataFrame(summaries), pd.DataFrame(warnings, columns=warning_columns), pd.DataFrame(events), pd.DataFrame(endpoints)


def add_context(examples, board, metric):
    saved = pd.read_csv(INDICATORS / f"recent_{board}_minute_context.csv.gz", index_col=0)
    saved.index = pd.to_datetime(saved.index, utc=True).tz_convert(ZONE)
    examples = examples.copy()
    if metric == "VOC":
        examples["current_status"] = saved.status_VOC_relative_response.reindex(examples.index)
    else:
        examples["current_warm_status"] = saved.status_SEN_T_warm_illustrative.reindex(examples.index)
        examples["current_cool_status"] = saved.status_SEN_T_cool_illustrative.reindex(examples.index)
    return examples


def plot_results(predictions, metrics, daily, selection):
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    for axis, (board, metric) in zip(axes.flat, [("0036", "VOC"), ("0020", "VOC"), ("0036", "SEN_T"), ("0020", "SEN_T")]):
        chosen = metrics[(metrics.board_id == board) & (metrics.metric == metric) & metrics.stage.eq("test")].set_index("candidate").loc[CANDIDATES]
        axis.bar(CANDIDATES, chosen.mae, color=["#94a3b8", "#0f766e", "#d97706"])
        for position, value in enumerate(chosen.mae):
            axis.text(position, value, f"{value:.3f}", ha="center", va="bottom")
        axis.set_title(f"{board} {metric}; validation-selected: {selection[f'{board}_{metric}']}")
        axis.set_ylabel("MAE (index points)" if metric == "VOC" else "MAE (C)")
        axis.set_ylim(0, chosen.mae.max() * 1.2)
    figure.suptitle("15-minute numeric forecast: later retrospective test, lower error is better")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(OUTPUT / "test_errors.png", dpi=155)
    plt.close(figure)
    figure, axes = plt.subplots(2, 2, figsize=(14, 8))
    cases = []
    for axis, (board, metric) in zip(axes.flat, [("0036", "VOC"), ("0020", "VOC"), ("0036", "SEN_T"), ("0020", "SEN_T")]):
        group = predictions[(predictions.board_id == board) & (predictions.metric == metric) & predictions.stage.eq("test")].copy()
        centre = group.loc[(group.actual-group.current).abs().idxmax(), "target_utc"]
        context = group[group.target_utc.between(centre-pd.Timedelta(hours=1), centre+pd.Timedelta(hours=2))]
        chosen = selection[f"{board}_{metric}"]
        time = pd.DatetimeIndex(context.target_utc).tz_convert(ZONE)
        axis.plot(time, context.actual, label="actual five-minute mean", color="#1d4ed8")
        axis.plot(time, context.persistence, label="15min earlier value", color="#94a3b8", linestyle="--")
        axis.plot(time, context[chosen], label=f"selected forecast: {chosen}", color="#0f766e")
        axis.set_title(f"{board} {metric}: largest observed 15min change context")
        axis.set_ylabel("index points" if metric == "VOC" else "C")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
        cases.append({"board_id": board, "metric": metric, "centre_target_utc": centre.isoformat(), "selected": chosen})
    figure.suptitle("Illustrations selected by actual change, not model success; x-axis is target time (Cyprus local)")
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(OUTPUT / "forecast_cases.png", dpi=155)
    plt.close(figure)
    figure, axes = plt.subplots(2, 2, figsize=(14, 8))
    for axis, (board, metric) in zip(axes.flat, [("0036", "VOC"), ("0020", "VOC"), ("0036", "SEN_T"), ("0020", "SEN_T")]):
        for candidate in CANDIDATES:
            group = daily[(daily.board_id == board) & (daily.metric == metric) & daily.stage.eq("test") & daily.candidate.eq(candidate)]
            axis.plot(pd.to_datetime(group.date_local), group.mae, label=candidate)
        axis.set_title(f"{board} {metric}")
        axis.set_ylabel("daily MAE (index points)" if metric == "VOC" else "daily MAE (C)")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle("Per-origin-date error on later days; dates, not minutes, are the stronger replication unit")
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(OUTPUT / "daily_errors.png", dpi=155)
    plt.close(figure)
    return cases


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")
    protected = all_protected()
    OUTPUT.mkdir(parents=True)
    protocol = {
        "analysis_date": "2026-12-07", "status": "specified_before_fitting", "boards": ["0036", "0020"], "targets": TARGETS,
        "horizon_minutes": 15, "target_definition": "trailing five-minute mean ending at origin+15min; observations span (origin+10,origin+15]",
        "input_definition": "own channel only, thirteen causal/known-clock features; no BME, cross-room, occupancy, door, sequence or weekday predictors",
        "features": FEATURES, "history": "31 consecutive observed minute bins,>=56/62 nominal raw readings; five-minute means need9/10 raw readings",
        "target_gate": "complete observed origin-to-target minute path and>=29/32 raw readings; future target gate is for scoring,not prediction input",
        "train_origin_start_local": START.isoformat(), "initial_fit_target_cutoff_local": TRAIN_END.isoformat(),
        "validation_origin_start_local": TRAIN_END.isoformat(), "validation_target_cutoff_local": VALIDATION_END.isoformat(),
        "test_origin_start_local": VALIDATION_END.isoformat(), "test_target_cutoff_local": END.isoformat(),
        "selection": "per board/target minimum validation MAE;ties<=1e-12 prefer persistence,then Ridge,then boosting;freeze before test",
        "fit_cadence": "origins at five-minute clock boundaries; all training targets available by cutoff", "evaluation_cadence": "one minute, common eligible timestamps across candidates",
        "refit": "all learned candidates refitted once on pre-test data after selection;no test-day updates or parameter search",
        "models": {"persistence": "current trailing5min mean", "ridge": "StandardScaler fitted on training only+Ridge(alpha10,cholesky)",
                   "boosting": "HistGradientBoostingRegressor squared_error,lr0.1,100iterations,15leaves,depth4,minleaf20,L2=1,early_stopping=False,seed42"},
        "model_target": "future five-minute mean minus current five-minute mean;add predicted change back;clip to sensor ranges VOC1..500,T-20..80,not comfort bands",
        "condition_rules": "VOC150high/130recovery are exploratory relative-index examples;T20/26illustrative policy,not adopted health/comfort guidance",
        "warning_rule": "3consecutive one-minute forecast flags,one warning per run;current condition must not already satisfy forecasted outcome",
        "warning_truth": "VOC first of5<=130recovery scores from prior indicator episodes;Tfirst threshold crossing of15consecutive outside-range scores",
        "warning_match": "same-kind sustained event begins>0and<=15min after warning;reference recall needs15eligible preceding origins;no future-confirmation borrowing beyond phase cutoff",
        "scope_limit": "retrospective chronological experiment on already-inspected dates,not prospective or independent final validation;no dashboard deployment or reopening classification",
        "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        "protected_hashes": protected,
        "code_hashes": {name: digest(ROOT/name) for name in ["compare_environment_forecasts.py", "test_environment_forecasts.py", "verify_environment_forecasts.py"]},
    }
    (OUTPUT / "protocol_before_fitting.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    episodes = pd.read_csv(INDICATORS / "episodes.csv", dtype={"board_id": str})
    examples_by_pair = {}
    feature_records = []
    for board, paths in SOURCES.items():
        raw, _ = merge_sources([read_frame(ROOT/path) for path in paths])
        assert raw.device.eq(board).all() and raw.board_id.eq(board).all()
        minute = minute_frame(raw)
        minute.index = minute.index.tz_convert(ZONE)
        index = pd.date_range(START+pd.Timedelta(minutes=1), END, freq="1min")
        minute = minute.reindex(index)
        for metric in TARGETS:
            examples = add_context(build_examples(minute, metric), board, metric)
            examples_by_pair[(board, metric)] = examples
            copied = examples.copy()
            copied.insert(0, "board_id", board)
            copied.insert(1, "metric", metric)
            feature_records.append(copied)
    pd.concat(feature_records).to_csv(OUTPUT / "eligible_examples.csv.gz", index=False, compression="gzip")
    predictions = []
    audit = []
    selection = {}
    for board, metric in examples_by_pair:
        examples = examples_by_pair[(board, metric)]
        training = training_rows(examples, TRAIN_END)
        validation = evaluation_rows(examples, "validation")
        assert len(training) >= 1000 and len(validation) >= 100
        validation = validation.copy()
        validation["persistence"] = validation.current
        for candidate in ["ridge", "boosting"]:
            model = fit_model(training, candidate)
            validation[candidate], validation[f"{candidate}_unclipped"] = forecast(model, validation, metric)
            audit.append({"board_id": board, "metric": metric, "stage": "initial", "candidate": candidate, "training_rows": len(training),
                          "first_training_origin": training.origin_utc.min().isoformat(), "last_training_origin": training.origin_utc.max().isoformat(),
                          "latest_training_target": training.target_utc.max().isoformat(), "fit_cutoff": TRAIN_END.isoformat(), "evaluation_first_origin": validation.origin_utc.min().isoformat()})
        scores = pd.DataFrame([{"candidate": candidate, **error_metrics(validation.actual, validation[candidate])} for candidate in CANDIDATES])
        selection[f"{board}_{metric}"] = select_candidate(scores)
        validation["board_id"], validation["metric"], validation["stage"] = board, metric, "validation"
        predictions.append(validation)
        print(f"Validation {board} {metric}: selected {selection[f'{board}_{metric}']}", flush=True)
    validation_predictions = pd.concat(predictions, ignore_index=True)
    validation_metrics, _ = numeric_tables(validation_predictions)
    validation_metrics.to_csv(OUTPUT / "validation_scores_before_test.csv", index=False)
    (OUTPUT / "selection_before_test.json").write_text(json.dumps({"selected": selection, "selection_rule": protocol["selection"],
                                                                   "validation_scores_sha256": digest(OUTPUT / "validation_scores_before_test.csv")}, indent=2), encoding="utf-8")
    saved_selection_hash = digest(OUTPUT / "selection_before_test.json")
    for board, metric in examples_by_pair:
        training = training_rows(examples_by_pair[(board, metric)], VALIDATION_END)
        testing = evaluation_rows(examples_by_pair[(board, metric)], "test").copy()
        testing["persistence"] = testing.current
        for candidate in ["ridge", "boosting"]:
            model = fit_model(training, candidate)
            testing[candidate], testing[f"{candidate}_unclipped"] = forecast(model, testing, metric)
            joblib.dump({"model": model, "board_id": board, "metric": metric, "features": FEATURES, "horizon_minutes": HORIZON_MINUTES,
                         "target": protocol["target_definition"], "delta_target": True, "fit_cutoff_local": VALIDATION_END.isoformat(),
                         "selected_on_validation": selection[f"{board}_{metric}"] == candidate, "deployed": False}, OUTPUT / f"{board}_{metric}_{candidate}.joblib", compress=3)
            audit.append({"board_id": board, "metric": metric, "stage": "refit", "candidate": candidate, "training_rows": len(training),
                          "first_training_origin": training.origin_utc.min().isoformat(), "last_training_origin": training.origin_utc.max().isoformat(),
                          "latest_training_target": training.target_utc.max().isoformat(), "fit_cutoff": VALIDATION_END.isoformat(), "evaluation_first_origin": testing.origin_utc.min().isoformat()})
        testing["board_id"], testing["metric"], testing["stage"] = board, metric, "test"
        predictions.append(testing)
    assert digest(OUTPUT / "selection_before_test.json") == saved_selection_hash
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(OUTPUT / "predictions.csv.gz", index=False, compression="gzip")
    pd.DataFrame(audit).to_csv(OUTPUT / "training_audit.csv", index=False)
    metrics, daily = numeric_tables(predictions)
    metrics.to_csv(OUTPUT / "numeric_metrics.csv", index=False)
    daily.to_csv(OUTPUT / "per_day.csv", index=False)
    actions, warnings, events, endpoints = action_tables(predictions, episodes)
    for name, table in [("action_summary", actions), ("warning_runs", warnings), ("reference_events", events), ("endpoint_counts", endpoints)]:
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    cases = plot_results(predictions, metrics, daily, selection)
    (OUTPUT / "selected_plot_contexts.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    for name, checksum in protected.items():
        assert digest(ROOT/name) == checksum, name
    for name, checksum in protocol["code_hashes"].items():
        assert digest(ROOT/name) == checksum, name
    manifest = {"status": "computed_pending_independent_verification", "models_fitted": len(audit), "final_artifacts": 8, "selected": selection,
                "protected_entries_unchanged": len(protected), "selection_before_test_sha256": saved_selection_hash,
                "outputs": {path.name: digest(path) for path in OUTPUT.iterdir() if path.is_file()}}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(metrics[metrics.stage.eq("test")].round(5).to_string(index=False), flush=True)
    print(actions[actions.stage.eq("test")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
