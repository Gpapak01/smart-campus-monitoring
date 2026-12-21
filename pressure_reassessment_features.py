import numpy as np
import pandas as pd

from train_experiment_models import METRICS


def build_pressure_history(readings):
    frame = readings.sort_values("timestamp_utc").reset_index(drop=True).copy()
    if frame.empty or frame.timestamp_utc.duplicated().any() or not frame.ID.eq(36).all():
        raise ValueError("Unique readings from board0036 are required.")
    frame[[*METRICS, "PRESS"]] = frame[[*METRICS, "PRESS"]].astype(float)
    frame["day"] = frame.timestamp_utc.dt.strftime("%Y-%m-%d")
    sen_columns = ["PM1", "PM2.5", "PM4", "PM10", "VOC", "NOx", "SEN_T", "SEN_H"]
    invalid = ~np.isfinite(frame[METRICS]).all(axis=1) | frame[sen_columns].eq(0).all(axis=1)
    invalid |= ~frame.BME_T.between(-40, 85) | ~frame.SEN_T.between(-40, 85)
    invalid |= ~frame.BME_H.between(0, 100) | ~frame.SEN_H.between(0, 100)
    invalid |= frame[["PM2.5", "PM10"]].lt(0).any(axis=1)
    bad_pressure = ~np.isfinite(frame.PRESS) | ~frame.PRESS.between(300, 1100)
    invalid |= bad_pressure
    breaks = frame.timestamp_utc.diff().dt.total_seconds().gt(45) | frame.day.ne(frame.day.shift())
    breaks |= invalid | invalid.shift(fill_value=True)
    pieces = []
    for _, segment in frame.loc[~invalid].groupby(breaks.cumsum()[~invalid], sort=False):
        values = segment.set_index("timestamp_utc").PRESS.astype(float)
        times = values.index
        output = pd.DataFrame(index=times)
        output["PRESS__current"] = values
        for minutes in [1, 5, 10, 15]:
            rolling = values.rolling(f"{minutes}min", min_periods=2)
            output[f"PRESS__mean_{minutes}min"] = rolling.mean()
            output[f"PRESS__std_{minutes}min"] = rolling.std()
            output[f"PRESS__minus_mean_{minutes}min"] = values - rolling.mean()
        lags = {}
        for minutes in [5, 10, 15]:
            targets = times - pd.Timedelta(minutes=minutes)
            positions = times.searchsorted(targets, side="right") - 1
            safe_positions = np.maximum(positions, 0)
            errors = (targets - times[safe_positions]).total_seconds().to_numpy()
            valid = (positions >= 0) & (errors >= 0) & (errors <= 45)
            lagged = values.iloc[safe_positions].copy()
            lagged.index = times
            lagged.loc[~valid] = np.nan
            lags[minutes] = lagged
        long_values = {"current": values}
        long_values.update({f"mean_{minutes}min": output[f"PRESS__mean_{minutes}min"] for minutes in [1, 5, 10, 15]})
        long_values.update({f"std_{minutes}min": output[f"PRESS__std_{minutes}min"] for minutes in [5, 15]})
        long_values.update({f"delta_{minutes}min": values - lags[minutes] for minutes in [5, 10, 15]})
        long_values["recent_5min_rate"] = (values - lags[5]) / 5
        long_values["preceding_5min_rate"] = (lags[5] - lags[10]) / 5
        long_values["rate_change"] = long_values["recent_5min_rate"] - long_values["preceding_5min_rate"]
        for name, value in long_values.items():
            output[f"long__PRESS__{name}"] = value
        age = (times - times[0]).total_seconds()
        output["pressure_ready_5min"] = age >= 300
        output["pressure_ready_15min"] = age >= 900
        pieces.append(output.reset_index())
    if not pieces:
        raise ValueError("No valid pressure segments.")
    result = pd.concat(pieces, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    return result, {"invalid_raw_rows": int(invalid.sum()), "bad_pressure_raw_rows": int(bad_pressure.sum()),
                    "raw_rows": len(frame), "valid_feature_rows": len(result)}


def pressure_columns(history, include_level=False):
    columns = ["PRESS__minus_mean_1min", "PRESS__minus_mean_5min", "PRESS__std_5min"]
    if history == "15min":
        columns += [f"PRESS__{statistic}_{minutes}min" for minutes in [10, 15] for statistic in ["minus_mean", "std"]]
    elif history != "5min":
        raise ValueError("Only the existing5min/extended histories are supported.")
    return [*columns, "PRESS__current"] if include_level else columns
