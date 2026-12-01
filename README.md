# Energy Demand Forecasting & Grid Analytics

An end-to-end time-series forecasting case study for hourly electricity demand. The project demonstrates feature engineering for temporal data, recursive multi-step forecasting, expanding-window backtesting, seasonal-naive benchmarking, model comparison, error analysis, and a small decision-support dashboard.

> **Portfolio case study.** The included demand and weather observations are synthetic and generated locally. They are intended to demonstrate methodology, not to represent an actual power grid.

## Business problem

An energy supplier or grid operator needs a reliable short-term estimate of electricity demand to plan generation, purchases, reserve capacity, and operational staffing. A forecast that performs well for one hour is not automatically reliable for a full day: errors can compound as the horizon grows.

This project answers:
- How accurately can the next 24–336 hours of demand be forecast?
- Does a machine-learning model outperform a weekly seasonal-naive baseline?
- How does error change across the forecast horizon?
- Which calendar, weather, and recent-load signals are useful?

## Key engineering decisions

- **Time-aware validation:** expanding-window backtests preserve chronological order; random train/test splitting is not used.
- **Recursive multi-step inference:** after the first forecast step, predicted load values are fed back as lags. The model never reads actual future demand.
- **Baseline first:** every evaluation is compared with a weekly seasonal-naive forecast.
- **External covariate contract:** future weather must be provided as a forecast input. The demo generator creates synthetic future weather only to make the workflow reproducible.
- **Final holdout:** the final 14 days are kept out of model selection and used once for an honest end-period evaluation.

## Architecture

```text
Hourly history + weather
        |
        v
Calendar / cyclic / lag / rolling features
        |
        +------> Expanding-window backtests ----> model selection
        |                                            |
        v                                            v
  Seasonal-naive baseline                    final model fit
                                                     |
Future weather --------------------------------------+
                                                     v
                                    recursive 24–336h forecast
                                                     |
                                      metrics / error by horizon
                                                     |
                                           dashboard + CSV
```

## Tech stack

Python 3.11+, pandas, NumPy, scikit-learn, joblib, Streamlit, pytest, GitHub Actions.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m energy_forecasting.train --years 2
python -m energy_forecasting.cli_forecast --hours 48
streamlit run app.py
pytest -q
```

Training writes the generated history, trained model, backtest comparison, final 14-day holdout metrics, and a sample 48-hour weather forecast. The forecast command accepts an external CSV with `timestamp,temp_c` columns.

## Forecast data contract

The future weather CSV must contain one row per hourly timestamp and a numeric `temp_c`. In a production system this should come from a weather forecast provider with an as-of timestamp. Historical measured temperature must not be substituted for future forecast temperature when simulating a live forecasting process.

## Repository layout

```text
src/energy_forecasting/
  data.py        # deterministic synthetic load and weather
  features.py    # time, cyclic, lag and rolling features
  modeling.py    # model candidates and expanding backtests
  forecast.py    # recursive ML and seasonal-naive forecasts
  train.py       # model selection and final holdout evaluation
  cli_forecast.py
app.py
tests/
.github/workflows/ci.yml
```

## Evaluation

Metrics include MAE, RMSE, sMAPE, and WAPE. Results are reported for both ML and seasonal-naive forecasts. The backtest uses several historical forecast origins; the final holdout is a later, untouched 14-day period. A model is considered useful only when it beats the baseline consistently enough for the business horizon—not merely because one aggregate score is lower.

## Limitations and production roadmap

Synthetic data cannot establish operational performance. A production deployment should ingest metered load and weather forecast vintages, handle daylight-saving transitions and missing meter intervals, evaluate by region and horizon, track forecast bias, and retrain under documented model governance. Include holidays and special events from an authoritative calendar, and monitor upstream weather forecast revisions.

## License

MIT.
