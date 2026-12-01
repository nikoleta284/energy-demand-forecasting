import numpy as np
import pandas as pd
import pytest

from energy_forecasting.data import generate_energy_data, generate_future_weather
from energy_forecasting.features import FEATURE_COLUMNS, make_supervised
from energy_forecasting.forecast import (
    recursive_forecast,
    seasonal_naive_forecast,
)


class ConstantRegressor:
    def predict(self, features):
        return np.full(len(features), 300.0)


def test_synthetic_series_is_reproducible():
    first = generate_energy_data(hours=600, seed=9)
    second = generate_energy_data(hours=600, seed=9)
    pd.testing.assert_frame_equal(first, second)
    assert first["timestamp"].is_monotonic_increasing
    assert (first["load_mw"] > 0).all()


def test_future_weather_starts_after_history():
    history = generate_energy_data(hours=240)
    weather = generate_future_weather(history["timestamp"].iloc[-1], hours=12)
    assert len(weather) == 12
    assert weather["timestamp"].iloc[0] > history["timestamp"].iloc[-1]
    assert weather["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()


def test_supervised_features_use_only_past_load():
    frame = generate_energy_data(hours=400)
    frame["load_mw"] = np.arange(len(frame), dtype=float)
    supervised = make_supervised(frame)
    first = supervised.iloc[0]
    assert first["load_mw"] == 168
    assert first["lag_1"] == 167
    assert first["lag_24"] == 144
    assert first["lag_168"] == 0
    assert first["rolling_mean_24"] == pytest.approx(np.mean(np.arange(144, 168)))
    assert len(FEATURE_COLUMNS) == 17


def test_recursive_forecast_feeds_predictions_back():
    history = generate_energy_data(hours=200)
    weather = generate_future_weather(history["timestamp"].iloc[-1], hours=5)
    result = recursive_forecast(ConstantRegressor(), history, weather)
    assert len(result) == 5
    assert result["forecast_mw"].eq(300.0).all()


def test_seasonal_naive_uses_previous_week_and_rolls_forward():
    history = generate_energy_data(hours=200)
    history["load_mw"] = np.arange(200, dtype=float)
    weather = generate_future_weather(history["timestamp"].iloc[-1], hours=2)
    baseline = seasonal_naive_forecast(history, weather)
    assert baseline["forecast_mw"].tolist() == [32.0, 33.0]


def test_forecast_rejects_short_history():
    history = generate_energy_data(hours=200).iloc[:100].copy()
    weather = generate_future_weather(history["timestamp"].iloc[-1], hours=2)
    with pytest.raises(ValueError, match="168"):
        recursive_forecast(ConstantRegressor(), history, weather)
