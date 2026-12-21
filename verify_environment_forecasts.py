import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from review_dashboard_indicators import digest


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "models/environment_forecast_v1"


def verify():
    protocol = json.loads((OUTPUT / "protocol_before_fitting.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    selection = json.loads((OUTPUT / "selection_before_test.json").read_text(encoding="utf-8"))
    for collection, base in [(protocol["protected_hashes"], ROOT), (manifest["outputs"], OUTPUT)]:
        for name, checksum in collection.items():
            assert digest(base/name) == checksum, name
    for name, checksum in protocol["code_hashes"].items():
        actual = digest(ROOT/name)
        if name == Path(__file__).name and actual != checksum:
            revision = json.loads((OUTPUT/"verification_revision.json").read_text(encoding="utf-8"))
            assert revision["original_sha256"] == checksum and revision["revised_sha256"] == actual
            assert revision["file"] == name and revision["forecast_method_changed"] is False
        else:
            assert actual == checksum, name
    assert digest(OUTPUT / "selection_before_test.json") == manifest["selection_before_test_sha256"]
    assert digest(OUTPUT / "validation_scores_before_test.csv") == selection["validation_scores_sha256"]
    predictions = pd.read_csv(OUTPUT / "predictions.csv.gz", dtype={"board_id": str}, float_precision="round_trip")
    examples = pd.read_csv(OUTPUT / "eligible_examples.csv.gz", dtype={"board_id": str}, float_precision="round_trip")
    for frame in [predictions, examples]:
        for name in ["origin_utc", "target_utc"]:
            frame[name] = pd.to_datetime(frame[name], utc=True)
    metrics = pd.read_csv(OUTPUT / "numeric_metrics.csv", dtype={"board_id": str})
    validation_scores = pd.read_csv(OUTPUT / "validation_scores_before_test.csv", dtype={"board_id": str})
    audit = pd.read_csv(OUTPUT / "training_audit.csv", dtype={"board_id": str})
    features = protocol["features"]
    indicator_protocol = json.loads((ROOT / "reports/indicator_feasibility_v1/protocol.json").read_text())
    raw_feature_checks = 0
    final_prediction_checks = 0
    for board in protocol["boards"]:
        pieces = []
        for name in indicator_protocol["sources"]:
            if f"node{board}_" in name:
                raw = pd.read_csv(ROOT/name, dtype="string")
                raw["time"] = pd.to_datetime(raw.created_at, format="mixed", utc=True)
                raw["VOC"] = pd.to_numeric(raw.VOC, errors="coerce").astype(float)
                raw["SEN_T"] = pd.to_numeric(raw.SEN_T, errors="coerce").astype(float)
                pieces.append(raw)
        raw = pd.concat(pieces).drop_duplicates("time").sort_values("time").set_index("time")
        for metric in protocol["targets"]:
            bounds = (1, 500) if metric == "VOC" else (-20, 80)
            valid = raw[metric].where(raw[metric].between(*bounds))
            minute = valid.resample("1min", label="right", closed="left").mean()
            count = valid.resample("1min", label="right", closed="left").count()
            minute.index = minute.index.tz_convert("Asia/Nicosia")
            count.index = count.index.tz_convert("Asia/Nicosia")
            index = pd.date_range(pd.Timestamp("2026-11-01 00:01", tz="Asia/Nicosia"), pd.Timestamp("2026-12-05", tz="Asia/Nicosia"), freq="1min")
            minute, count = minute.reindex(index), count.reindex(index)
            smooth = minute.rolling(5, min_periods=5).mean().where(count.rolling(5, min_periods=5).sum().ge(9))
            computed = pd.DataFrame(index=index)
            computed["level_1m"] = minute
            for window in [5, 15, 30]:
                computed[f"mean_{window}m"] = minute.rolling(window, min_periods=window).mean()
                computed[f"std_{window}m"] = minute.rolling(window, min_periods=window).std(ddof=1)
                computed[f"difference_{window}m"] = minute.diff(window)
            computed["range_30m"] = minute.rolling(30, min_periods=30).max()-minute.rolling(30, min_periods=30).min()
            known_target_clock = index + pd.Timedelta(minutes=15)
            clock = known_target_clock.hour + known_target_clock.minute/60
            computed["target_hour_sin"] = np.sin(2*np.pi*clock/24)
            computed["target_hour_cos"] = np.cos(2*np.pi*clock/24)
            computed["current"] = smooth
            computed["actual"] = smooth.shift(-15)
            history = minute.notna().rolling(31, min_periods=31).sum().eq(31) & count.rolling(31, min_periods=31).sum().ge(56)
            future = minute.notna().rolling(16, min_periods=16).sum().shift(-15).eq(16) & count.rolling(16, min_periods=16).sum().shift(-15).ge(29)
            computed = computed.loc[history & future & computed.notna().all(axis=1)]
            saved = examples[(examples.board_id == board) & (examples.metric == metric)].set_index("origin_utc").sort_index()
            assert list(saved.index) == list(computed.index.tz_convert("UTC"))
            np.testing.assert_allclose(saved[features+["current", "actual"]], computed[features+["current", "actual"]], rtol=0, atol=1e-9)
            raw_feature_checks += len(saved)
            for stage in ["validation", "test"]:
                lower = pd.Timestamp("2026-11-19", tz="Asia/Nicosia") if stage == "validation" else pd.Timestamp("2026-11-23", tz="Asia/Nicosia")
                upper = pd.Timestamp("2026-11-23", tz="Asia/Nicosia") if stage == "validation" else pd.Timestamp("2026-12-05", tz="Asia/Nicosia")
                group = predictions[(predictions.board_id == board) & (predictions.metric == metric) & predictions.stage.eq(stage)].copy()
                eligible = saved[(saved.index >= lower) & saved.target_utc.le(upper)]
                assert list(group.origin_utc) == list(eligible.index)
                assert (group.target_utc-group.origin_utc).eq(pd.Timedelta(minutes=15)).all()
                np.testing.assert_allclose(group.persistence, group.current, rtol=0, atol=1e-10)
                for candidate in ["persistence", "ridge", "boosting"]:
                    error = group[candidate].to_numpy()-group.actual.to_numpy()
                    reported = metrics[(metrics.board_id == board) & (metrics.metric == metric) & metrics.stage.eq(stage) & metrics.candidate.eq(candidate)].iloc[0]
                    assert len(group) == reported.rows
                    assert np.isclose(np.abs(error).mean(), reported.mae)
                    assert np.isclose(np.sqrt(np.square(error).mean()), reported.rmse)
                    assert np.isclose(error.mean(), reported.bias)
                    assert np.isclose(np.quantile(np.abs(error),0.9), reported.p90_absolute_error)
                if stage == "test":
                    for candidate in ["ridge", "boosting"]:
                        payload = joblib.load(OUTPUT/f"{board}_{metric}_{candidate}.joblib")
                        assert payload["features"] == features and payload["deployed"] is False
                        assert pd.Timestamp(payload["fit_cutoff_local"]) == pd.Timestamp("2026-11-23", tz="Asia/Nicosia")
                        fit_rows = saved[(saved.target_utc <= lower) & (saved.index.minute % 5 == 0)]
                        if candidate == "ridge":
                            np.testing.assert_allclose(payload["model"].named_steps["standardscaler"].mean_, fit_rows[features].mean(), rtol=0, atol=1e-9)
                        else:
                            assert not payload["model"].do_early_stopping_ and payload["model"].n_iter_ == 100
                        with threadpool_limits(limits=2):
                            reproduced = group.current.to_numpy()+payload["model"].predict(group[features])
                        np.testing.assert_allclose(np.clip(reproduced, *bounds), group[candidate], rtol=0, atol=1e-8)
                        final_prediction_checks += len(group)
            comparison = validation_scores[(validation_scores.board_id == board) & (validation_scores.metric == metric)].copy()
            comparison["order"] = comparison.candidate.map({"persistence": 0, "ridge": 1, "boosting": 2})
            minimum = comparison.mae.min()
            chosen = comparison[comparison.mae.le(minimum+1e-12)].sort_values("order").iloc[0].candidate
            assert chosen == selection["selected"][f"{board}_{metric}"]
    for record in audit.to_dict("records"):
        cutoff = pd.Timestamp(record["fit_cutoff"])
        assert pd.Timestamp(record["latest_training_target"]) <= cutoff <= pd.Timestamp(record["evaluation_first_origin"])
        assert pd.Timestamp(record["last_training_origin"])+pd.Timedelta(minutes=15) <= cutoff
    endpoints = pd.read_csv(OUTPUT/"endpoint_counts.csv", dtype={"board_id": str})
    for row in endpoints.itertuples():
        assert row.true_positive+row.false_positive+row.false_negative+row.true_negative == row.eligible_origins
        assert row.true_positive+row.false_negative == row.positive_origins
        chosen = predictions[(predictions.board_id == row.board_id) & (predictions.metric == row.metric) & predictions.stage.eq(row.stage)]
        if row.question == "VOC_recovery_at_horizon":
            enabled = chosen.current_status.eq(1) & chosen.current.gt(130)
            truth, predicted = chosen.actual.le(130), chosen[row.candidate].le(130)
        elif row.question == "VOC_high_at_horizon":
            enabled = chosen.current_status.eq(1) & chosen.current.gt(150)
            truth, predicted = chosen.actual.gt(150), chosen[row.candidate].gt(150)
        elif row.question == "warm_at_horizon_illustrative":
            enabled = chosen.current_warm_status.eq(0) & chosen.current.le(26)
            truth, predicted = chosen.actual.gt(26), chosen[row.candidate].gt(26)
        else:
            enabled = chosen.current_cool_status.eq(0) & chosen.current.ge(20)
            truth, predicted = chosen.actual.lt(20), chosen[row.candidate].lt(20)
        assert int((enabled & truth & predicted).sum()) == row.true_positive
        assert int((enabled & ~truth & predicted).sum()) == row.false_positive
        assert int((enabled & truth & ~predicted).sum()) == row.false_negative
        assert int((enabled & ~truth & ~predicted).sum()) == row.true_negative
    daily = pd.read_csv(OUTPUT/"per_day.csv", dtype={"board_id": str})
    for row in daily.itertuples():
        chosen = predictions[(predictions.board_id == row.board_id) & (predictions.metric == row.metric) & predictions.stage.eq(row.stage)]
        dates = chosen.origin_utc.dt.tz_convert("Asia/Nicosia").dt.strftime("%Y-%m-%d")
        chosen = chosen[dates.eq(row.date_local)]
        assert len(chosen) == row.rows
        assert np.isclose((chosen[row.candidate]-chosen.actual).abs().mean(), row.mae)
        assert np.isclose((chosen.persistence-chosen.actual).abs().mean()-row.mae, row.mae_improvement)
    actions = pd.read_csv(OUTPUT/"action_summary.csv", dtype={"board_id": str})
    warnings = pd.read_csv(OUTPUT/"warning_runs.csv", dtype={"board_id": str})
    events = pd.read_csv(OUTPUT/"reference_events.csv", dtype={"board_id": str})
    for row in actions.to_dict("records"):
        chosen = predictions[(predictions.board_id == row["board_id"]) & (predictions.metric == row["metric"]) & predictions.stage.eq(row["stage"])].copy()
        end = pd.Timestamp("2026-11-23", tz="Asia/Nicosia") if row["stage"] == "validation" else pd.Timestamp("2026-12-05", tz="Asia/Nicosia")
        extension = 4 if row["kind"] == "VOC_recovery" else 14
        chosen = chosen[chosen.origin_utc+pd.Timedelta(minutes=15+extension) <= end]
        if row["kind"] == "VOC_recovery":
            enabled = chosen.current_status.eq(1) & chosen.current.gt(130)
            flagged = enabled & chosen[row["candidate"]].le(130)
        elif row["kind"] == "warm":
            enabled = chosen.current_warm_status.eq(0) & chosen.current.le(26)
            flagged = enabled & chosen[row["candidate"]].gt(26)
        else:
            enabled = chosen.current_cool_status.eq(0) & chosen.current.ge(20)
            flagged = enabled & chosen[row["candidate"]].lt(20)
        times = pd.DatetimeIndex(chosen.origin_utc)
        flags = pd.Series(flagged.to_numpy(), index=times)
        runs = (flags.ne(flags.shift()) | times.to_series().diff().ne(pd.Timedelta(minutes=1))).cumsum()
        run_lengths = flags.astype(int).groupby(runs).cumsum()
        expected_warnings = list(times[flags & run_lengths.eq(3)])
        mask = warnings.board_id.eq(row["board_id"]) & warnings.metric.eq(row["metric"]) & warnings.stage.eq(row["stage"]) & warnings.candidate.eq(row["candidate"]) & warnings.kind.eq(row["kind"])
        saved = warnings[mask]
        assert list(pd.to_datetime(saved.warning_utc, utc=True)) == expected_warnings
        assert len(saved) == row["warning_runs"]
        assert saved.supported_by_sustained_event.sum() == row["supported_warning_runs"]
        assert len(saved)-saved.supported_by_sustained_event.sum() == row["unsupported_warning_runs"]
        assert enabled.sum() == row["eligible_origin_minutes"]
        event_mask = events.board_id.eq(row["board_id"]) & events.metric.eq(row["metric"]) & events.stage.eq(row["stage"]) & events.candidate.eq(row["candidate"]) & events.kind.eq(row["kind"])
        reference = events[event_mask]
        available = set(times)
        evaluated = 0
        detected = 0
        for event in reference.to_dict("records"):
            event_time = pd.Timestamp(event["event_utc"])
            required = pd.date_range(event_time-pd.Timedelta(minutes=15), event_time-pd.Timedelta(minutes=1), freq="1min")
            eligible = all(time in available for time in required)
            leads = [(event_time-time).total_seconds()/60 for time in expected_warnings if pd.Timedelta(0) < event_time-time <= pd.Timedelta(minutes=15)]
            assert eligible == event["evaluable"]
            assert (eligible and bool(leads)) == event["early_warning"]
            if eligible and leads:
                assert max(leads) == event["best_lead_minutes"]
            evaluated += int(eligible)
            detected += int(eligible and bool(leads))
        assert evaluated == row["evaluable_reference_events"]
        assert detected == row["events_with_early_warning"]
        assert len(reference) == row["reference_events"]
        for warning in saved.to_dict("records"):
            emitted = pd.Timestamp(warning["warning_utc"])
            leads = [(pd.Timestamp(event)-emitted).total_seconds()/60 for event in reference.event_utc if pd.Timedelta(0) < pd.Timestamp(event)-emitted <= pd.Timedelta(minutes=15)]
            assert bool(leads) == warning["supported_by_sustained_event"]
            if leads:
                assert min(leads) == warning["lead_minutes"]
    print(f"Verified {raw_feature_checks:,} examples against raw-source features/targets; {final_prediction_checks:,} saved-model test predictions reproduced.")
    print(f"Verified all24numeric score rows,{len(daily)}daily records,four validation-only selections,16fit audit records,{len(endpoints)}endpoint count rows,{len(actions)}warning/event summaries and{len(protocol['protected_hashes'])}unchanged protected files.")


if __name__ == "__main__":
    verify()
