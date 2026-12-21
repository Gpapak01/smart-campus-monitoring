import hashlib
import html
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reports/indicator_feasibility_v1"
ZONE = "Asia/Nicosia"
CHANNELS = ["SEN_T", "BME_T", "SEN_H", "BME_H", "VOC", "NOx", "PM1", "PM2.5", "PM4", "PM10", "PRESS", "AX", "AY", "AZ", "BATT"]
CORE = ["SEN_T", "BME_T", "SEN_H", "BME_H", "VOC", "NOx", "PM1", "PM2.5", "PM4", "PM10", "PRESS"]
UNITS = {"SEN_T": "C", "BME_T": "C", "SEN_H": "%RH", "BME_H": "%RH", "VOC": "index", "NOx": "index", "PRESS": "hPa"}
SOURCES = {
    "0036": [
        "data/raw/node0036_experiments_2026-10-14_to_2026-11-30_download_20261130T150438226091Z/readings.csv",
        "data/raw/node0036_experiments_2026-11-04_to_2026-12-05_download_20261205T172621650453Z/readings.csv",
    ],
    "0020": [
        "data/raw/node0020_experiments_2026-10-14_to_2026-11-30_download_20261130T150438251825Z/readings.csv",
        "data/raw/node0020_experiments_2026-11-04_to_2026-12-05_download_20261205T172725952294Z/readings.csv",
    ],
}
OLDER = "data/archive/iot_raw_readings_2026-03-28_to_2026-04-26.csv"
START = pd.Timestamp("2026-11-01", tz=ZONE)
BOUNDARY = pd.Timestamp("2026-11-23", tz=ZONE)
END = pd.Timestamp("2026-12-05", tz=ZONE)
OLD_START = pd.Timestamp("2026-04-01", tz=ZONE)
OLD_END = pd.Timestamp("2026-04-26", tz=ZONE)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def protected_hashes():
    folder = ROOT / "models/occupancy_equal_blend_v1"
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    protected = dict(protocol["source_hashes"])
    protected.update({f"models/occupancy_equal_blend_v1/{name}": checksum for name, checksum in manifest["outputs"].items()})
    for name, expected in protected.items():
        if digest(ROOT / name) != expected:
            raise AssertionError(f"Protected source changed: {name}")
    return protected


def read_frame(path):
    frame = pd.read_csv(path, dtype="string")
    frame["timestamp"] = pd.to_datetime(frame.created_at, format="mixed", utc=True, errors="raise")
    for column in CHANNELS + ["SEQ"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    frame["device"] = pd.to_numeric(frame.ID, errors="raise").astype(int).astype(str).str.zfill(4)
    frame["board_id"] = pd.to_numeric(frame.board_id, errors="raise").astype(int).astype(str).str.zfill(4)
    return frame


def merge_sources(frames):
    combined = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    duplicated = combined[combined.timestamp.duplicated(keep=False)]
    if not duplicated.empty:
        comparison = duplicated.groupby("timestamp")[CHANNELS + ["SEQ", "device", "board_id"]].nunique(dropna=False)
        if comparison.gt(1).any().any():
            raise AssertionError("Conflicting payloads at the same board timestamp")
    unique = combined.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    return unique, len(combined) - len(unique)


def valid_values(raw):
    values = raw[CHANNELS].replace([np.inf, -np.inf], np.nan).copy()
    for column in ["PM1", "PM2.5", "PM4", "PM10"]:
        values[column] = values[column].where(values[column].between(0, 1000))
    for column in ["VOC", "NOx"]:
        values[column] = values[column].where(values[column].between(1, 500))
    for column in ["SEN_H", "BME_H"]:
        values[column] = values[column].where(values[column].between(0, 100))
    for column in ["SEN_T", "BME_T"]:
        values[column] = values[column].where(values[column].between(-20, 80))
    values["PRESS"] = values.PRESS.where(values.PRESS.between(850, 1100))
    values["BATT"] = values.BATT.where(values.BATT.eq(-1) | values.BATT.between(0, 100))
    return values


def minute_frame(raw):
    values = valid_values(raw)
    frame = values.resample("1min", label="right", closed="left").mean()
    counts = values.resample("1min", label="right", closed="left").count()
    sequence_reset = raw.SEQ.diff().lt(0)
    lost_contact = raw.index.to_series().diff().gt(pd.Timedelta(minutes=10))
    starts = raw.index[sequence_reset | lost_contact].union(raw.index[:1])
    for column, hours in [("VOC", 1), ("NOx", 6)]:
        for anchor in starts:
            frame.loc[(frame.index >= anchor) & (frame.index < anchor + pd.Timedelta(hours=hours)), column] = np.nan
    for column in CHANNELS:
        frame[f"n_{column}"] = counts[column]
    return frame


def five_minute(frame, column):
    signal = frame[column]
    smooth = signal.rolling(5, min_periods=5).mean()
    counts = frame[f"n_{column}"].rolling(5, min_periods=5).sum()
    return smooth.where(counts.ge(9))


def phase(index, dataset):
    if dataset == "older_context":
        return pd.Series("older_context", index=index)
    return pd.Series(np.where(index <= BOUNDARY, "development", "later_review"), index=index)


def scoring_days(index):
    return (index - pd.Timedelta(minutes=1)).normalize().nunique()


def expected_profile(signal, dataset):
    if dataset == "older_context":
        return pd.Series(np.nan, index=signal.index), np.nan
    development = signal[signal.index <= BOUNDARY]
    hourly = development.resample("1h").median()
    centre = hourly.groupby(hourly.index.hour).median().reindex(range(24))
    if centre.isna().any():
        raise AssertionError("Expected profile needs every local hour in development data")
    positions = np.arange(24) + 0.5
    points = np.r_[positions - 24, positions, positions + 24]
    levels = np.tile(centre.to_numpy(), 3)
    local_hour = signal.index.hour + signal.index.minute / 60
    expected = pd.Series(np.interp(local_hour, points, levels), index=signal.index)
    deviation = (signal - expected).abs()
    cutoff = deviation[deviation.index <= BOUNDARY].quantile(0.99)
    return expected, float(cutoff)


def detect_runs(signal, trigger, recovery, dwell, clear):
    values = signal.to_numpy(dtype=float)
    triggers = trigger.fillna(False).to_numpy(dtype=bool)
    recoveries = recovery.fillna(False).to_numpy(dtype=bool)
    states = np.full(len(signal), np.nan)
    episodes = []
    active = False
    run_length = 0
    clear_length = 0
    start_position = None
    confirmation_position = None
    for position, value in enumerate(values):
        if not np.isfinite(value):
            if active:
                episodes.append((start_position, confirmation_position, position, "data_gap"))
            active = False
            run_length = 0
            clear_length = 0
            continue
        states[position] = float(active)
        if not active:
            run_length = run_length + 1 if triggers[position] else 0
            if run_length >= dwell:
                start_position = position - dwell + 1
                confirmation_position = position
                active = True
                states[position] = 1
                clear_length = 0
                run_length = 0
        else:
            clear_length = clear_length + 1 if recoveries[position] else 0
            if clear_length >= clear:
                episodes.append((start_position, confirmation_position, position, "recovered"))
                active = False
                states[position] = 0
                clear_length = 0
    if active:
        episodes.append((start_position, confirmation_position, len(signal), "window_end"))
    return pd.Series(states, index=signal.index), episodes


def rule_specs():
    specs = []
    for column in ["SEN_T", "BME_T"]:
        specs.extend([
            {"rule": f"{column}_warm_illustrative", "metric": column, "kind": "above", "threshold": 26, "recovery": 25.5, "dwell": 15, "clear": 15, "basis": "Illustrative 20-26C policy, NOT validated comfort guidance"},
            {"rule": f"{column}_cool_illustrative", "metric": column, "kind": "below", "threshold": 20, "recovery": 20.5, "dwell": 15, "clear": 15, "basis": "Illustrative 20-26C policy, NOT validated comfort guidance"},
        ])
    for column in ["SEN_H", "BME_H"]:
        specs.extend([
            {"rule": f"{column}_high", "metric": column, "kind": "above", "threshold": 60, "recovery": 57, "dwell": 30, "clear": 10, "basis": "EPA below60% moisture guidance; dwell/hysteresis are engineering choices"},
            {"rule": f"{column}_low_context", "metric": column, "kind": "below", "threshold": 30, "recovery": 33, "dwell": 30, "clear": 10, "basis": "EPA ideal30-50% context; NOT a health danger boundary"},
        ])
    specs.extend([
        {"rule": "VOC_relative_response", "metric": "VOC", "kind": "above", "threshold": 150, "recovery": 130, "dwell": 10, "clear": 5, "basis": "Manufacturer purifier EXAMPLE; NOT a health or ventilation limit"},
        {"rule": "VOC_strong_response_context", "metric": "VOC", "kind": "above", "threshold": 250, "recovery": 200, "dwell": 10, "clear": 5, "basis": "Predeclared descriptive strength check, NOT a health threshold"},
        {"rule": "NOx_response", "metric": "NOx", "kind": "above", "threshold": 20, "recovery": 10, "dwell": 10, "clear": 5, "basis": "Manufacturer purifier EXAMPLE; NOT an NO2 limit"},
    ])
    for column, daily_reference in [("PM2.5", 15), ("PM10", 45)]:
        specs.extend([
            {"rule": f"{column}_relative_episode", "metric": column, "kind": "relative", "dwell": 10, "clear": 5, "basis": "Prior24h median:trigger max(3*baseline,baseline+5),clear max(2*baseline,baseline+3); all project choices"},
            {"rule": f"{column}_24h_comparison", "metric": column, "kind": "daily", "threshold": daily_reference, "dwell": 1, "clear": 1, "basis": "WHO24h concentration reference; 95%coverage/no5minoutage is project quality gate, NOT compliance assessment"},
        ])
    return specs


def build_rule(frame, spec):
    metric = spec["metric"]
    signal = five_minute(frame, metric)
    kind = spec["kind"]
    if kind == "relative":
        past = frame[metric].shift(5)
        history_ready = past.notna().rolling(1440, min_periods=1440).sum().ge(1296)
        history_ready &= frame.index >= frame.index[0] + pd.Timedelta(minutes=1444)
        baseline = past.rolling(1440, min_periods=1296).median().where(history_ready)
        trigger_level = pd.concat([3 * baseline, baseline + 5], axis=1).max(axis=1, skipna=False)
        recovery_level = pd.concat([2 * baseline, baseline + 3], axis=1).max(axis=1, skipna=False)
        signal = signal.where(baseline.notna())
        trigger = signal.gt(trigger_level)
        recovery = signal.le(recovery_level)
    elif kind == "daily":
        missing = frame[metric].isna()
        missing_run = missing.groupby(missing.ne(missing.shift()).cumsum()).cumsum()
        bad_gap = missing_run.rolling(1440, min_periods=1440).max().ge(5)
        raw_count = frame[f"n_{metric}"].rolling(1440, min_periods=1440).sum()
        signal = frame[metric].rolling(1440, min_periods=1368).mean()
        signal = signal.where(raw_count.ge(2736) & ~bad_gap)
        trigger_level = pd.Series(spec["threshold"], index=frame.index)
        recovery_level = trigger_level
        trigger = signal.gt(trigger_level)
        recovery = signal.le(recovery_level)
    else:
        trigger_level = pd.Series(spec["threshold"], index=frame.index)
        recovery_level = pd.Series(spec["recovery"], index=frame.index)
        if kind == "above":
            trigger, recovery = signal.gt(trigger_level), signal.le(recovery_level)
        else:
            trigger, recovery = signal.lt(trigger_level), signal.ge(recovery_level)
    return signal, trigger, recovery, trigger_level, recovery_level


def evaluate_rules(frame, dataset, board):
    records = []
    summaries = []
    states = pd.DataFrame(index=frame.index)
    periods = phase(frame.index, dataset)
    signals = {}
    for spec in rule_specs():
        signal, trigger, recovery, trigger_level, recovery_level = build_rule(frame, spec)
        state, runs = detect_runs(signal, trigger, recovery, spec["dwell"], spec["clear"])
        states[spec["rule"]] = state
        signals[spec["rule"]] = signal
        for start_position, confirmation_position, stop_position, ending in runs:
            start = frame.index[start_position]
            confirmed = frame.index[confirmation_position]
            end = frame.index[stop_position] if stop_position < len(frame) else frame.index[-1]
            block = signal.iloc[start_position:stop_position]
            records.append({"dataset": dataset, "board_id": board, "rule": spec["rule"], "metric": spec["metric"],
                            "period_at_confirmation": periods.iloc[confirmation_position], "start_local": start.isoformat(),
                            "confirmed_local": confirmed.isoformat(), "end_local_exclusive": end.isoformat(),
                            "start_utc": start.tz_convert("UTC").isoformat(), "confirmed_utc": confirmed.tz_convert("UTC").isoformat(),
                            "end_utc_exclusive": end.tz_convert("UTC").isoformat(), "ending": ending,
                            "observed_minutes": (end - start).total_seconds() / 60,
                            "display_minutes": int(state.iloc[confirmation_position:stop_position].eq(1).sum()),
                            "minimum": block.min(), "median": block.median(), "maximum": block.max(),
                            "trigger_at_confirmation": trigger_level.iloc[confirmation_position],
                            "recovery_at_confirmation": recovery_level.iloc[confirmation_position],
                            "left_context_unknown": start_position == 0 or pd.isna(signal.iloc[start_position - 1])})
        for period in periods.unique():
            selected = periods.eq(period)
            available = int(state[selected].notna().sum())
            confirmed_here = sum(periods.iloc[confirmation_position] == period for _, confirmation_position, _, _ in runs)
            summaries.append({"dataset": dataset, "board_id": board, "period": period, "rule": spec["rule"],
                              "metric": spec["metric"], "eligible_minutes": available,
                              "unavailable_minutes": int(selected.sum()) - available,
                              "above_trigger_minutes": int((trigger & selected & signal.notna()).sum()),
                              "active_minutes": int(state[selected].eq(1).sum()),
                              "active_fraction_of_eligible": state[selected].eq(1).sum() / available if available else np.nan,
                              "episode_confirmations": confirmed_here,
                              "days_with_active_status": int(scoring_days(state[selected][state[selected].eq(1)].index))})
    return pd.DataFrame(records), pd.DataFrame(summaries), states, signals


def summarize(raw, frame, dataset, board):
    raw_local = raw.copy()
    raw_local.index = raw.index.tz_convert(ZONE)
    selected_raw = raw_local[(raw_local.index >= frame.index[0] - pd.Timedelta(minutes=1)) & (raw_local.index < frame.index[-1])]
    values = valid_values(selected_raw)
    statistics = []
    changes = []
    hourly_records = []
    expected_records = []
    periods = phase(frame.index, dataset)
    for metric in CHANNELS:
        data = values[metric]
        statistics.append({"dataset": dataset, "board_id": board, "metric": metric, "unit": UNITS.get(metric, "ug/m3" if metric.startswith("PM") else "device units"),
                           "raw_rows": len(data), "valid_rows": int(data.count()), "invalid_rows": int(data.isna().sum()),
                           "minimum": data.min(), "p10": data.quantile(0.1), "median": data.median(), "p90": data.quantile(0.9),
                           "p99": data.quantile(0.99), "maximum": data.max(), "distinct_values": data.nunique(),
                           "fraction_equal_1": data.eq(1).sum() / data.count() if data.count() else np.nan,
                           "fraction_near_ceiling_495": data.ge(495).sum() / data.count() if data.count() else np.nan})
        if metric not in CORE:
            continue
        signal = five_minute(frame, metric)
        expected, cutoff = expected_profile(signal, dataset)
        if metric in ["SEN_T", "BME_T", "SEN_H", "BME_H"]:
            floor = 1 if metric.endswith("_T") else 5
            cutoff = max(floor, cutoff) if np.isfinite(cutoff) else cutoff
            deviation = (signal - expected).abs()
            for period in periods.unique():
                chosen = periods.eq(period)
                usable = deviation[chosen].dropna()
                expected_records.append({"dataset": dataset, "board_id": board, "metric": metric, "period": period,
                                         "reference": "equal-day local-hour medians from development only, cyclic interpolation",
                                         "development_absolute_deviation_p99_with_floor": cutoff,
                                         "eligible_minutes": len(usable), "fraction_beyond_reference": usable.gt(cutoff).mean(),
                                         "median_signed_deviation": (signal - expected)[chosen].median()})
        for hour in range(24):
            selection = signal[signal.index.hour == hour]
            hourly_records.append({"dataset": dataset, "board_id": board, "metric": metric, "hour_local": hour,
                                   "p10": selection.quantile(0.1), "median": selection.median(), "p90": selection.quantile(0.9)})
        for minutes in [5, 15, 30]:
            delta = signal - signal.shift(minutes)
            continuous = frame[metric].notna().rolling(minutes + 5, min_periods=minutes + 5).sum().eq(minutes + 5)
            delta = delta.where(continuous)
            for period in periods.unique():
                selected = delta[periods.eq(period)].dropna()
                changes.append({"dataset": dataset, "board_id": board, "period": period, "metric": metric,
                                "separation_minutes": minutes, "comparisons": len(selected), "median_absolute_change": selected.abs().median(),
                                "p90_absolute_change": selected.abs().quantile(0.9), "p95_absolute_change": selected.abs().quantile(0.95),
                                "maximum_rise": selected.max(), "maximum_fall": selected.min()})
    daily = values.groupby(values.index.normalize()).count().reset_index(names="date_local")
    daily.insert(0, "board_id", board)
    daily.insert(0, "dataset", dataset)
    daily["expected_raw_rows"] = 2880
    daily["minimum_core_coverage"] = daily[CORE].min(axis=1) / 2880
    offsets = []
    for first, second in [("BME_T", "SEN_T"), ("BME_H", "SEN_H"), ("PM10", "PM2.5"), ("PM4", "PM10"), ("PM1", "PM2.5")]:
        paired = values[[first, second]].dropna()
        delta = paired[first] - paired[second]
        offsets.append({"dataset": dataset, "board_id": board, "first": first, "second": second, "pairs": len(paired),
                        "difference_p10": delta.quantile(0.1), "difference_median": delta.median(), "difference_p90": delta.quantile(0.9),
                        "correlation": paired[first].corr(paired[second]), "fraction_equal_within_0_05": delta.abs().le(0.05).mean()})
    return pd.DataFrame(statistics), daily, pd.DataFrame(offsets), pd.DataFrame(changes), pd.DataFrame(hourly_records), pd.DataFrame(expected_records)


def plot_overview(frames, dataset, output):
    figure, axes = plt.subplots(5, 2, figsize=(15, 12), sharex=True)
    for position, board in enumerate(["0036", "0020"]):
        frame = frames[(dataset, board)]
        hourly = frame[CORE].resample("1h").mean()
        for axis, columns, title in zip(axes[:, position], [["SEN_T", "BME_T"], ["SEN_H", "BME_H"], ["VOC"], ["PM2.5", "PM10"], ["NOx"]],
                                        ["Temperature (C)", "Humidity (%RH)", "VOC index", "Particles (ug/m3)", "NOx index"]):
            for column in columns:
                axis.plot(hourly.index, hourly[column], label=column, linewidth=1)
            axis.set_ylabel(title)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8, loc="upper right")
        axes[0, position].set_title(f"Room / board {board}")
        if dataset == "recent":
            for axis in axes[:, position]:
                axis.axvline(BOUNDARY.to_pydatetime(), color="black", linestyle="--", alpha=0.4)
    figure.suptitle(f"{dataset}: hourly means, Cyprus local time; gaps are not filled", fontsize=13)
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output, dpi=155)
    plt.close(figure)


def plot_cases(frames, episodes, output):
    figure, axes = plt.subplots(3, 2, figsize=(15, 9))
    records = []
    for position, board in enumerate(["0036", "0020"]):
        frame = frames[("recent", board)]
        for axis, metric, rule in zip(axes[:, position], ["VOC", "SEN_H", "PM2.5"],
                                      ["VOC_relative_response", "SEN_H_high", "PM2.5_relative_episode"]):
            candidates = episodes[(episodes.dataset == "recent") & (episodes.board_id == board) & (episodes.rule == rule)]
            if len(candidates):
                row = candidates.sort_values("maximum", ascending=False).iloc[0]
                centre = pd.Timestamp(row.confirmed_local)
                label = "strongest recorded candidate (selected illustration, not validation)"
            else:
                signal = five_minute(frame, metric)
                centre = signal.idxmax()
                label = "no qualifying candidate; maximum-context example"
            context = frame[(frame.index >= centre - pd.Timedelta(hours=2)) & (frame.index < centre + pd.Timedelta(hours=3))]
            smoothed = five_minute(frame, metric).reindex(context.index)
            axis.plot(context.index, context[metric], color="#94a3b8", linewidth=0.6, label="one-minute mean")
            axis.plot(context.index, smoothed, color="#0f766e", linewidth=1.4, label="trailing five-minute mean")
            axis.axvline(centre.to_pydatetime(), color="#ea580c", linestyle="--", label="confirmation / selected centre")
            if metric in ["VOC", "SEN_H"]:
                axis.axhline(150 if metric == "VOC" else 60, color="#b91c1c", linestyle=":", label="screening reference, not danger limit")
            axis.set_title(f"{board}: {metric}; {centre.strftime('%b%d %H:%M')} local", fontsize=10)
            axis.set_ylabel(UNITS.get(metric, "ug/m3"))
            axis.grid(alpha=0.2)
            axis.legend(fontsize=6)
            records.append({"board_id": board, "metric": metric, "centre_local": centre.isoformat(), "selection": label})
    figure.suptitle("Selected recent contexts; reference crossings do not identify their cause", fontsize=12)
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=150)
    plt.close(figure)
    return records


def plot_sensor_disagreement(frames, output):
    figure, axes = plt.subplots(2, 2, figsize=(14, 7))
    contexts = []
    for position, board in enumerate(["0036", "0020"]):
        frame = frames[("recent", board)]
        centre = (frame.BME_T - frame.SEN_T).idxmax()
        context = frame[(frame.index >= centre - pd.Timedelta(hours=2)) & (frame.index <= centre + pd.Timedelta(hours=2))]
        for axis, columns, label in [(axes[0, position], ["BME_T", "SEN_T"], "Temperature (C)"), (axes[1, position], ["BME_H", "SEN_H"], "Humidity (%RH)")]:
            for column in columns:
                axis.plot(context.index, context[column], label=column)
            axis.axvline(centre.to_pydatetime(), linestyle="--", color="#94a3b8")
            axis.set_ylabel(label)
            axis.grid(alpha=0.2)
            axis.legend()
        axes[0, position].set_title(f"{board}: maximum sensor disagreement, {centre.strftime('%b%d %H:%M')} local")
        contexts.append({"board_id": board, "time_local": centre.isoformat(), "BME_T": frame.BME_T.loc[centre], "SEN_T": frame.SEN_T.loc[centre],
                         "BME_H": frame.BME_H.loc[centre], "SEN_H": frame.SEN_H.loc[centre]})
    figure.suptitle("Selected disagreement contexts: neither channel is an independent room reference")
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=150)
    plt.close(figure)
    return contexts


def plot_old_particles(frames, output):
    figure, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for position, board in enumerate(["0036", "0020"]):
        full = frames[("older_context", board)]
        context = full.loc["2026-04-02":"2026-04-05"]
        for metric in ["PM2.5", "PM10"]:
            axes[0, position].plot(context.index, five_minute(full, metric).reindex(context.index), label=metric)
            spec = {"metric": metric, "kind": "daily", "threshold": 15 if metric == "PM2.5" else 45}
            daily, _, _, _, _ = build_rule(full, spec)
            axes[1, position].plot(context.index, daily.reindex(context.index), label=f"{metric} rolling24h")
        for level, label in [(15, "WHO PM2.5 24h reference"), (45, "WHO PM10 24h reference")]:
            axes[1, position].axhline(level, linestyle=":", label=label, alpha=0.6)
        axes[0, position].set_title(f"{board}: April context, separate from November review")
        for axis in axes[:, position]:
            axis.set_ylabel("ug/m3")
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
    figure.suptitle("Five-minute episode versus coverage-qualified 24h estimate; source/cause unknown")
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Will not overwrite completed review: {OUTPUT}")
    protected = protected_hashes()
    sources = [name for paths in SOURCES.values() for name in paths] + [OLDER]
    source_hashes = {name: digest(ROOT / name) for name in sources}
    OUTPUT.mkdir(parents=True)
    protocol = {
        "status": "specified_before_computation", "analysis_date": "2026-12-06", "task": "indicator feasibility, no forecast fitting or classification",
        "sources": source_hashes, "protected_entries": len(protected), "timezone": ZONE,
        "code_hashes": {name: digest(ROOT / name) for name in ["review_dashboard_indicators.py", "test_dashboard_indicators.py"]},
        "recent_window_local": [START.isoformat(), END.isoformat()], "development_end_exclusive_local": BOUNDARY.isoformat(),
        "older_context_window_local": [OLD_START.isoformat(), OLD_END.isoformat()],
        "interpretation": "retrospective data already explored elsewhere; later_review is a fixed temporal check, not pristine validation",
        "aggregation": "right-labelled, left-closed one-minute means; five complete minutes and at least9/10 raw readings for five-minute mean; no interpolation",
        "gas_readiness": "conservatively exclude VOC1h/NOx6h from first archived observation, sequence decrease or >10min gap; these are context flags, not proven device reboots",
        "daily_particle_gate": "24h window,>=95%valid minutes and raw sample counts, no>=5minute missing run; rolling estimate, not WHO compliance method",
        "expected_profile": "development equal-day hourly medians, cyclic interpolation; descriptive context only;99th percentile absolute development deviations with1C/5pp floors; not applied to April",
        "rules": rule_specs(), "threshold_tuning": False, "models_trained": 0,
        "preservation": "do not edit raw archives, supervised inputs/models, dashboards, firmware or thesis draft",
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    frames = {}
    audit = []
    gaps = []
    collected = {name: [] for name in ["statistics", "daily_coverage", "sensor_offsets", "observed_changes", "hourly_profiles", "expected_context", "episodes", "rule_summary"]}
    older = read_frame(ROOT / OLDER)
    for board, paths in SOURCES.items():
        raw, duplicates = merge_sources([read_frame(ROOT / name) for name in paths])
        if not raw.device.eq(board).all() or not raw.board_id.eq(board).all():
            raise AssertionError(f"Board identity mismatch: {board}")
        for dataset, full, start, end in [
            ("recent", raw, START, END),
            ("older_context", older[older.board_id.eq(board)].set_index("timestamp").sort_index(), OLD_START, OLD_END),
        ]:
            if full.index.has_duplicates:
                raise AssertionError("Unexpected duplicated timestamp")
            minutes = minute_frame(full)
            minutes.index = minutes.index.tz_convert(ZONE)
            frame = minutes[(minutes.index > start) & (minutes.index <= end)].copy()
            expected_index = pd.date_range(start + pd.Timedelta(minutes=1), end, freq="1min")
            frame = frame.reindex(expected_index)
            frames[(dataset, board)] = frame
            selected = full[(full.index >= start) & (full.index < end)]
            audit.append({"dataset": dataset, "board_id": board, "rows": len(selected), "expected_rows": (end-start).total_seconds()/30,
                          "coverage": len(selected)/((end-start).total_seconds()/30), "first_utc": selected.index.min().isoformat(),
                          "last_utc": selected.index.max().isoformat(), "identical_overlapping_rows_collapsed_recent": duplicates if dataset == "recent" else 0,
                          "sequence_decreases": int(selected.SEQ.diff().lt(0).sum()),
                          "pm_order_violations": int((selected.PM1.gt(selected["PM2.5"]) | selected["PM2.5"].gt(selected.PM4) | selected.PM4.gt(selected.PM10)).sum())})
            differences = full.index.to_series().diff()
            for timestamp, duration in differences[differences.gt(pd.Timedelta(seconds=45))].items():
                if timestamp >= start and timestamp < end:
                    gaps.append({"dataset": dataset, "board_id": board, "end_utc": timestamp.isoformat(), "duration_seconds": duration.total_seconds(),
                                 "before_seq": full.SEQ.shift().loc[timestamp], "after_seq": full.SEQ.loc[timestamp]})
            tables = summarize(full, frame, dataset, board)
            for name, table in zip(["statistics", "daily_coverage", "sensor_offsets", "observed_changes", "hourly_profiles", "expected_context"], tables):
                collected[name].append(table)
            episodes, summary, states, _ = evaluate_rules(frame, dataset, board)
            collected["episodes"].append(episodes)
            collected["rule_summary"].append(summary)
            context = frame[CORE].copy()
            for column in states:
                context[f"status_{column}"] = states[column]
            context.index.name = "time_local_end_of_minute"
            context.to_csv(OUTPUT / f"{dataset}_{board}_minute_context.csv.gz", compression="gzip")
            print(f"Reviewed {dataset} board{board}: {len(selected):,}raw readings, {len(episodes)}candidate episodes", flush=True)
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()}
    for name, table in tables.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    pd.DataFrame(audit).to_csv(OUTPUT / "source_audit.csv", index=False)
    pd.DataFrame(gaps).to_csv(OUTPUT / "gaps.csv", index=False)
    cross = []
    for dataset in ["recent", "older_context"]:
        first, second = frames[(dataset, "0036")], frames[(dataset, "0020")]
        for metric in CORE:
            first_signal, second_signal = five_minute(first, metric), five_minute(second, metric)
            paired = pd.concat([first_signal, second_signal], axis=1, keys=["0036", "0020"])
            common = paired.dropna()
            continuous = paired.notna().all(axis=1).rolling(16, min_periods=16).sum().eq(16)
            change = paired.diff(15).where(continuous, axis=0).dropna()
            cross.append({"dataset": dataset, "metric": metric, "paired_minutes": len(common),
                          "level_correlation": common["0036"].corr(common["0020"]),
                          "fifteen_minute_change_correlation": change["0036"].corr(change["0020"]),
                          "median_0036_minus_0020": (common["0036"]-common["0020"]).median()})
        plot_overview(frames, dataset, OUTPUT / f"{dataset}_overview.png")
    pd.DataFrame(cross).to_csv(OUTPUT / "cross_room_context.csv", index=False)
    cases = plot_cases(frames, tables["episodes"], OUTPUT / "selected_recent_cases.png")
    (OUTPUT / "selected_cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    disagreements = plot_sensor_disagreement(frames, OUTPUT / "sensor_disagreement.png")
    (OUTPUT / "sensor_disagreement_cases.json").write_text(json.dumps(disagreements, indent=2), encoding="utf-8")
    plot_old_particles(frames, OUTPUT / "older_particle_context.png")
    for name, expected in source_hashes.items():
        assert digest(ROOT / name) == expected, name
    assert protected_hashes() == protected
    manifest = {"status": "computed_pending_interpretation_and_independent_checks", "models_trained": 0,
                "protected_entries_unchanged": len(protected), "source_files_unchanged": len(source_hashes),
                "source_audit": audit, "outputs": {path.name: digest(path) for path in OUTPUT.iterdir() if path.is_file()}}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(tables["statistics"][tables["statistics"].metric.isin(["SEN_T", "BME_T", "SEN_H", "BME_H", "VOC", "NOx", "PM2.5"])].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
