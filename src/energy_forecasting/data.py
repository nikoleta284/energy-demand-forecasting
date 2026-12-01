"""Deterministic hourly synthetic load and temperature series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def temperature_profile(timestamps: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    ts = pd.DatetimeIndex(timestamps)
    annual = np.sin(2 * np.pi * (ts.day_of_year.to_numpy() - 100) / 365.25)
    daily = np.sin(2 * np.pi * (ts.hour.to_numpy() - 8) / 24)
    return 14.0 + 10.5 * annual + 3.2 * daily


def generate_energy_data(
    hours: int = 24 * 365 * 2, start: str = "2023-01-01", seed: int = 17
) -> pd.DataFrame:
    """Create hourly demand with daily, weekly, seasonal, and weather effects."""
    if hours < 24 * 8:
        raise ValueError("At least eight days of hourly data are required.")
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start, periods=hours, freq="h")
    hour = timestamps.hour.to_numpy()
    dow = timestamps.day_of_week.to_numpy()
    doy = timestamps.day_of_year.to_numpy()
    temp = temperature_profile(timestamps)

    daily_cycle = 32 * np.sin(2 * np.pi * (hour - 8) / 24)
    evening_peak = 23 * np.exp(-0.5 * ((hour - 19) / 2.2) ** 2)
    weekly_pattern = np.where(dow >= 5, -24.0, 0.0)
    annual_pattern = 18 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    heating = 2.8 * np.maximum(17 - temp, 0)
    cooling = 2.0 * np.maximum(temp - 23, 0)
    noise = rng.normal(0, 7.5, size=hours)

    load = (
        315 + daily_cycle + evening_peak + weekly_pattern
        + annual_pattern + heating + cooling + noise
    )
    return pd.DataFrame({
        "timestamp": timestamps,
        "temp_c": np.round(temp, 2),
        "load_mw": np.maximum(load, 80).round(2),
    })


def generate_future_weather(
    last_timestamp: pd.Timestamp, hours: int = 48
) -> pd.DataFrame:
    """Create demo future weather; production should use a forecast vintage."""
    if hours < 1:
        raise ValueError("hours must be positive.")
    timestamps = pd.date_range(
        start=pd.Timestamp(last_timestamp) + pd.Timedelta(hours=1),
        periods=hours,
        freq="h",
    )
    return pd.DataFrame({
        "timestamp": timestamps,
        "temp_c": np.round(temperature_profile(timestamps), 2),
    })
