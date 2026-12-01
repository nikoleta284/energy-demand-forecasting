"""Recursive multi-step inference and seasonal-naive baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecasting.features import FEATURE_COLUMNS, build_feature_row


def recursive_forecast(
    model: object, history: pd.DataFrame, future_weather: pd.DataFrame
) -> pd.DataFrame:
    """Forecast each future timestamp while feeding predictions back into lag features."""
    required_history = {"timestamp", "load_mw"}
    required_weather = {"timestamp", "temp_c"}
    if not required_history.issubset(history.columns):
        raise ValueError(f"History must contain {sorted(required_history)}")
    if not required_weather.issubset(future_weather.columns):
        raise ValueError(f"Future weather must contain {sorted(required_weather)}")
    ordered_history = history.sort_values("timestamp")
    values = ordered_history["load_mw"].astype(float).tolist()
    weather = future_weather.sort_values("timestamp")
    if len(values) < 168:
        raise ValueError("History must contain at least 168 hourly observations.")

    rows = []
    for item in weather.itertuples(index=False):
        features = build_feature_row(pd.Timestamp(item.timestamp), float(item.temp_c), values)
        prediction = float(np.asarray(model.predict(features[FEATURE_COLUMNS])).reshape(-1)[0])
        prediction = max(prediction, 0.0)
        values.append(prediction)
        rows.append({
            "timestamp": pd.Timestamp(item.timestamp),
            "temp_c": float(item.temp_c),
            "forecast_mw": prediction,
        })
    return pd.DataFrame(rows)


def seasonal_naive_forecast(
    history: pd.DataFrame, future_weather: pd.DataFrame, season_length: int = 168
) -> pd.DataFrame:
    """Weekly seasonal baseline, also rolled forward recursively for long horizons."""
    values = history.sort_values("timestamp")["load_mw"].astype(float).tolist()
    if len(values) < season_length:
        raise ValueError(f"Need at least {season_length} observations for seasonal naive.")
    rows = []
    for item in future_weather.sort_values("timestamp").itertuples(index=False):
        prediction = float(values[-season_length])
        values.append(prediction)
        rows.append({
            "timestamp": pd.Timestamp(item.timestamp),
            "temp_c": float(item.temp_c),
            "forecast_mw": prediction,
        })
    return pd.DataFrame(rows)


def forecast_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Actual and predicted arrays must have the same non-zero shape.")
    error = actual - predicted
    denominator = np.maximum(np.abs(actual) + np.abs(predicted), 1e-8)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "smape_pct": float(np.mean(2 * np.abs(error) / denominator) * 100),
        "wape_pct": float(np.sum(np.abs(error)) / max(np.sum(np.abs(actual)), 1e-8) * 100),
    }
