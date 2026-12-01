"""Chronological model comparison with expanding-window backtesting."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from energy_forecasting.features import FEATURE_COLUMNS, make_supervised
from energy_forecasting.forecast import forecast_metrics, recursive_forecast, seasonal_naive_forecast


def candidate_models(seed: int = 42) -> dict[str, object]:
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.06, max_leaf_nodes=20,
            l2_regularization=2.0, random_state=seed,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=120, max_depth=16, min_samples_leaf=4,
            max_features=0.85, n_jobs=-1, random_state=seed,
        ),
    }


def expanding_window_backtest(
    frame: pd.DataFrame, horizon: int = 168, seed: int = 42
) -> pd.DataFrame:
    """Compare candidates on three chronological origins, recursively forecasting each horizon."""
    if len(frame) < 2000:
        raise ValueError("At least 2,000 hourly observations are required for backtesting.")
    model_errors: dict[str, list[float]] = {name: [] for name in candidate_models(seed)}
    rows = []
    for fold, fraction in enumerate((0.60, 0.75, 0.90), start=1):
        split = int(len(frame) * fraction)
        history = frame.iloc[:split].copy()
        future = frame.iloc[split:split + horizon].copy()
        if len(future) != horizon:
            continue
        training = make_supervised(history)
        X_train, y_train = training[FEATURE_COLUMNS], training["load_mw"]

        baseline = seasonal_naive_forecast(history, future)
        baseline_metrics = forecast_metrics(
            future["load_mw"].to_numpy(), baseline["forecast_mw"].to_numpy()
        )
        rows.append({
            "fold": fold, "model": "seasonal_naive",
            "train_end": history["timestamp"].max(),
            "mae": baseline_metrics["mae"], "rmse": baseline_metrics["rmse"],
            "smape_pct": baseline_metrics["smape_pct"], "wape_pct": baseline_metrics["wape_pct"],
        })

        for name, estimator in candidate_models(seed).items():
            estimator.fit(X_train, y_train)
            prediction = recursive_forecast(estimator, history, future[["timestamp", "temp_c"]])
            metrics = forecast_metrics(
                future["load_mw"].to_numpy(), prediction["forecast_mw"].to_numpy()
            )
            model_errors[name].append(metrics["mae"])
            rows.append({
                "fold": fold, "model": name, "train_end": history["timestamp"].max(),
                "mae": metrics["mae"], "rmse": metrics["rmse"],
                "smape_pct": metrics["smape_pct"], "wape_pct": metrics["wape_pct"],
            })

    if not rows:
        raise ValueError("No complete backtest folds could be created.")
    results = pd.DataFrame(rows)
    summary = results.groupby("model")["mae"].mean().sort_values()
    results.attrs["mean_mae_by_model"] = summary.to_dict()
    return results
