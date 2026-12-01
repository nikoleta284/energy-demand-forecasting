"""CLI for a recursive forecast using a supplied future-weather CSV."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from energy_forecasting.forecast import recursive_forecast


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a recursive hourly demand forecast.")
    parser.add_argument("--history", default="data/energy_history.csv")
    parser.add_argument("--weather", default="data/future_weather.csv")
    parser.add_argument("--hours", type=int, default=48)
    parser.add_argument("--output", default="reports/forecast.csv")
    args = parser.parse_args()
    if args.hours < 1:
        raise ValueError("--hours must be positive.")
    history = pd.read_csv(args.history, parse_dates=["timestamp"])
    weather = pd.read_csv(args.weather, parse_dates=["timestamp"]).head(args.hours)
    if len(weather) < args.hours:
        raise ValueError(f"Weather file contains fewer than {args.hours} hourly rows.")
    model = joblib.load("models/energy_model.joblib")
    result = recursive_forecast(model, history, weather)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Created {len(result)} hourly forecasts -> {output}")


if __name__ == "__main__":
    main()
