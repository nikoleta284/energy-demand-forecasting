"""Leakage-aware calendar, weather, lag, and rolling features."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "temp_c", "hour", "day_of_week", "month", "day_of_year", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "annual_sin", "annual_cos",
    "lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168",
]


def build_feature_row(
    timestamp: pd.Timestamp, temp_c: float, history_load: list[float] | np.ndarray
) -> pd.DataFrame:
    """Build one prediction row from observations/predictions strictly before timestamp."""
    values = np.asarray(history_load, dtype=float)
    if len(values) < 168:
        raise ValueError("At least 168 historical hourly load values are required.")
    ts = pd.Timestamp(timestamp)
    hour, dow, doy = ts.hour, ts.day_of_week, ts.day_of_year
    row = {
        "temp_c": float(temp_c),
        "hour": hour,
        "day_of_week": dow,
        "month": ts.month,
        "day_of_year": doy,
        "is_weekend": int(dow >= 5),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "annual_sin": np.sin(2 * np.pi * doy / 365.25),
        "annual_cos": np.cos(2 * np.pi * doy / 365.25),
        "lag_1": values[-1],
        "lag_24": values[-24],
        "lag_168": values[-168],
        "rolling_mean_24": float(np.mean(values[-24:])),
        "rolling_mean_168": float(np.mean(values[-168:])),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def make_supervised(frame: pd.DataFrame) -> pd.DataFrame:
    """Transform chronological observations into supervised rows without look-ahead."""
    required = {"timestamp", "temp_c", "load_mw"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = frame.sort_values("timestamp").reset_index(drop=True).copy()
    ts = pd.to_datetime(data["timestamp"])
    data["hour"] = ts.dt.hour
    data["day_of_week"] = ts.dt.day_of_week
    data["month"] = ts.dt.month
    data["day_of_year"] = ts.dt.day_of_year
    data["is_weekend"] = (ts.dt.day_of_week >= 5).astype(int)
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)
    data["dow_sin"] = np.sin(2 * np.pi * data["day_of_week"] / 7)
    data["dow_cos"] = np.cos(2 * np.pi * data["day_of_week"] / 7)
    data["annual_sin"] = np.sin(2 * np.pi * data["day_of_year"] / 365.25)
    data["annual_cos"] = np.cos(2 * np.pi * data["day_of_year"] / 365.25)
    previous = data["load_mw"].shift(1)
    data["lag_1"] = data["load_mw"].shift(1)
    data["lag_24"] = data["load_mw"].shift(24)
    data["lag_168"] = data["load_mw"].shift(168)
    data["rolling_mean_24"] = previous.rolling(24).mean()
    data["rolling_mean_168"] = previous.rolling(168).mean()
    return data.dropna(subset=FEATURE_COLUMNS + ["load_mw"]).reset_index(drop=True)
