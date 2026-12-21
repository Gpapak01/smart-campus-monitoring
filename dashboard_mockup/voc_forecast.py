from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_limits

from review_dashboard_indicators import five_minute

if TYPE_CHECKING:
    from dashboard_mockup.kios_data import LiveRoomView


MODEL_ROOT = Path(__file__).resolve().parents[1] / "models/environment_forecast_v1"
MODEL_HASHES = {
    "0020": "3f984473c515cea81321ad9f6b4e84328551233a6c909bac2777131759321d9e",
    "0036": "aec24bbb901cd9bfc2078d406193d5760dd1fb1ee19069d5f93a61c92613167f",
}
FEATURES = ["level_1m", "mean_5m", "mean_15m", "mean_30m", "std_5m", "std_15m", "std_30m",
            "difference_5m", "difference_15m", "difference_30m", "range_30m", "target_hour_sin", "target_hour_cos"]
HORIZON_MINUTES = 15
MODEL_LOCK = RLock()


@dataclass(frozen=True)
class VocForecast:
    origin: pd.Timestamp
    value: float | None = None
    current: float | None = None
    reason: str = ""

    @property
    def target(self) -> pd.Timestamp:
        return self.origin + pd.Timedelta(minutes=HORIZON_MINUTES)


@lru_cache(maxsize=2)
def load_voc_model(board_id: str):
    if board_id not in MODEL_HASHES:
        raise ValueError("Unsupported forecasting room.")
    content = (MODEL_ROOT / f"{board_id}_VOC_boosting.joblib").read_bytes()
    if hashlib.sha256(content).hexdigest() != MODEL_HASHES[board_id]:
        raise ValueError("Saved forecasting model checksum mismatch.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = joblib.load(io.BytesIO(content))
    expected = {"board_id": board_id, "metric": "VOC", "features": FEATURES,
                "horizon_minutes": HORIZON_MINUTES, "delta_target": True, "selected_on_validation": True}
    if any(bundle.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved forecasting model metadata mismatch.")
    model = bundle["model"]
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Saved forecasting input order mismatch.")
    return model


def forecast_input(minutes: pd.DataFrame, origin: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    if minutes.empty or not isinstance(minutes.index, pd.DatetimeIndex):
        raise ValueError("Recent VOC history is unavailable.")
    if origin.tzinfo is None or minutes.index.tz is None:
        raise ValueError("A timezone-aware forecasting clock is required.")
    frame = minutes.loc[minutes.index <= origin, ["VOC", "n_VOC"]].copy()
    frame = frame.tz_convert("Asia/Nicosia")
    expected = pd.date_range(origin - pd.Timedelta(minutes=30), origin, freq="min").tz_convert("Asia/Nicosia")
    recent = frame.reindex(expected)
    if (recent.VOC.isna().any() or not recent.VOC.between(1, 500).all()
            or recent.n_VOC.isna().any() or recent.n_VOC.sum() < 56
            or recent.n_VOC.iloc[-5:].sum() < 9):
        raise ValueError("About 31 continuous valid minute bins with adequate coverage are needed after gaps or warm-up.")
    signal = frame.VOC
    features = pd.DataFrame(index=frame.index)
    features["level_1m"] = signal
    for window in (5, 15, 30):
        features[f"mean_{window}m"] = signal.rolling(window, min_periods=window).mean()
        features[f"std_{window}m"] = signal.rolling(window, min_periods=window).std(ddof=1)
        features[f"difference_{window}m"] = signal - signal.shift(window)
    features["range_30m"] = signal.rolling(30, min_periods=30).max() - signal.rolling(30, min_periods=30).min()
    target_time = frame.index + pd.Timedelta(minutes=HORIZON_MINUTES)
    hour = target_time.hour + target_time.minute / 60
    features["target_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["target_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    inputs = features.loc[[expected[-1]], FEATURES]
    current = float(five_minute(frame, "VOC").loc[expected[-1]])
    if not np.isfinite(inputs.to_numpy()).all() or not np.isfinite(current):
        raise ValueError("Recent VOC forecasting inputs are incomplete.")
    return inputs, current


def predict_voc(board_id: str, minutes: pd.DataFrame, now: datetime) -> VocForecast:
    origin = pd.Timestamp(now).floor("min")
    if board_id not in MODEL_HASHES:
        return VocForecast(origin, reason="No saved VOC model is available for this room.")
    try:
        inputs, current = forecast_input(minutes, origin)
    except (ValueError, KeyError, TypeError):
        return VocForecast(origin, reason="About 31 continuous valid minute bins with adequate coverage are needed after gaps or warm-up.")
    try:
        with MODEL_LOCK, threadpool_limits(limits=2):
            delta = np.asarray(load_voc_model(board_id).predict(inputs), dtype=float)
        if delta.shape != (1,) or not np.isfinite(delta[0]):
            raise ValueError("Invalid model output.")
        predicted = float(np.clip(current + delta[0], 1, 500))
        return VocForecast(origin, value=predicted, current=current)
    except Exception:
        return VocForecast(origin, reason="The saved VOC model could not be loaded or evaluated. Check the server model files and environment.")


def outlook_text(forecast: VocForecast, active_response: bool = False) -> str:
    if forecast.value is None:
        return f"Forecast unavailable. {forecast.reason}"
    start = (forecast.target - pd.Timedelta(minutes=5)).tz_convert("Asia/Nicosia")
    end = forecast.target.tz_convert("Asia/Nicosia")
    change = forecast.value - forecast.current
    direction = "decrease" if change < -5 else "increase" if change > 5 else "change little"
    if forecast.value > 150:
        state = ("Expected to remain above the 150 response boundary." if forecast.current > 150
                 else "The estimated average would be above the 150 response boundary.")
    elif forecast.value <= 130 and active_response:
        state = "The estimated average is in the clearing range (at or below 130); sustained clearing is not confirmed."
    elif active_response:
        state = "The estimated average is at or below 150, but above the 130 clearing boundary."
    else:
        state = ("Expected to remain at or below the 150 response boundary." if forecast.current <= 150
                 else "The estimated average would be at or below the 150 response boundary.")
    return (f"Expected to {direction}. "
            f"Estimated average: about {forecast.value:.0f} during {start:%d %b %H:%M}–{end:%d %b %H:%M} Cyprus time. "
            f"{state} A point estimate, not a safety assessment.")


def attach_voc_forecast(view: LiveRoomView, now: datetime) -> LiveRoomView:
    origin = pd.Timestamp(now).floor("min")
    if view.room.stale:
        forecast = VocForecast(origin, reason="Recent uploads are stale or unavailable.")
    elif view.error:
        forecast = VocForecast(origin, reason="The latest KIOS refresh failed; a new outlook is withheld.")
    else:
        forecast = predict_voc(view.room.board_id, view.minutes, now)
    conditions = dict(view.conditions)
    detail = conditions["voc"].detail
    if not view.room.stale and np.isfinite(view.room.voc):
        position = "below" if view.room.voc < 150 else "above" if view.room.voc > 150 else "at"
        detail = (f"Now: {position} the selected response boundary (150). "
                  "Adaptive relative index, not a concentration or safety rating.")
    conditions["voc"] = replace(conditions["voc"], detail=detail,
                                outlook=outlook_text(forecast, view.room.voc_active))
    return replace(view, room=replace(view.room, voc_forecast=forecast.value), conditions=conditions, forecast=forecast)
