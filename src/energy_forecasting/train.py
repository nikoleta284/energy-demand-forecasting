"""Train candidates, select by expanding-window MAE, and evaluate final holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from energy_forecasting.data import generate_energy_data, generate_future_weather
from energy_forecasting.features import FEATURE_COLUMNS, make_supervised
from energy_forecasting.forecast import forecast_metrics, recursive_forecast, seasonal_naive_forecast
from energy_forecasting.modeling import candidate_models, expanding_window_backtest


def run_training(years: int = 2, seed: int = 42) -> dict:
    if years < 1:
        raise ValueError("years must be at least one.")
    root = Path.cwd()
    data_dir, model_dir, report_dir = root / "data", root / "models", root / "reports"
    for directory in (data_dir, model_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    series = generate_energy_data(hours=24 * 365 * years, seed=seed)
    holdout_hours = 24 * 14
    development, holdout = series.iloc[:-holdout_hours].copy(), series.iloc[-holdout_hours:].copy()
    if len(development) < 2000:
        raise ValueError("Not enough history after reserving the 14-day holdout.")

    backtest = expanding_window_backtest(development, horizon=168, seed=seed)
    mean_errors = backtest.groupby("model")["mae"].mean().sort_values()
    ml_errors = mean_errors.drop(labels=["seasonal_naive"], errors="ignore")
    selected_name = str(ml_errors.index[0])
    estimator = candidate_models(seed)[selected_name]

    supervised = make_supervised(development)
    estimator.fit(supervised[FEATURE_COLUMNS], supervised["load_mw"])
    prediction = recursive_forecast(
        estimator, development, holdout[["timestamp", "temp_c"]]
    )
    baseline = seasonal_naive_forecast(
        development, holdout[["timestamp", "temp_c"]]
    )
    comparison = holdout[["timestamp", "temp_c", "load_mw"]].rename(
        columns={"load_mw": "actual_mw"}
    )
    comparison["model_forecast_mw"] = prediction["forecast_mw"].to_numpy()
    comparison["seasonal_naive_mw"] = baseline["forecast_mw"].to_numpy()
    model_metrics = forecast_metrics(
        comparison["actual_mw"].to_numpy(), comparison["model_forecast_mw"].to_numpy()
    )
    baseline_metrics = forecast_metrics(
        comparison["actual_mw"].to_numpy(), comparison["seasonal_naive_mw"].to_numpy()
    )

    metadata = {
        "selected_model": selected_name,
        "selection_metric": "mean recursive MAE across expanding-window folds",
        "backtest_mean_mae": {str(k): float(v) for k, v in mean_errors.to_dict().items()},
        "holdout_days": 14,
        "holdout_model_metrics": model_metrics,
        "holdout_seasonal_naive_metrics": baseline_metrics,
        "rows": int(len(series)),
        "seed": seed,
        "synthetic_data": True,
        "features": FEATURE_COLUMNS,
    }
    series.to_csv(data_dir / "energy_history.csv", index=False)
    weather = generate_future_weather(series["timestamp"].iloc[-1], hours=48)
    weather.to_csv(data_dir / "future_weather.csv", index=False)
    joblib.dump(estimator, model_dir / "energy_model.joblib", compress=3)
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    backtest.to_csv(report_dir / "backtest_results.csv", index=False)
    comparison.to_csv(report_dir / "holdout_forecast.csv", index=False)
    (report_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the electricity demand forecasting project.")
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_training(args.years, args.seed), indent=2))


if __name__ == "__main__":
    main()
