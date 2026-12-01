"""Streamlit dashboard for the demand forecasting case study."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Energy Demand Forecast", page_icon="⚡", layout="wide")
st.title("Energy Demand Forecasting")
st.caption("Hourly load · recursive multi-step inference · chronological backtesting")

metrics_path = Path("reports/metrics.json")
history_path = Path("data/energy_history.csv")
forecast_path = Path("reports/holdout_forecast.csv")
if not metrics_path.exists() or not history_path.exists() or not forecast_path.exists():
    st.warning("Run python -m energy_forecasting.train first to build the model and reports.")
    st.stop()

metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
history = pd.read_csv(history_path, parse_dates=["timestamp"])
holdout = pd.read_csv(forecast_path, parse_dates=["timestamp"])
model_metrics = metadata["holdout_model_metrics"]
baseline_metrics = metadata["holdout_seasonal_naive_metrics"]

a, b, c, d = st.columns(4)
a.metric("Selected model", metadata["selected_model"].replace("_", " ").title())
b.metric("Holdout MAE", f'{model_metrics["mae"]:.1f} MW')
c.metric("Seasonal baseline MAE", f'{baseline_metrics["mae"]:.1f} MW')
improvement = (1 - model_metrics["mae"] / baseline_metrics["mae"]) * 100
d.metric("MAE vs baseline", f"{improvement:+.1f}%")

st.subheader("Historical demand")
st.line_chart(history.set_index("timestamp")["load_mw"].tail(24 * 14))

st.subheader("Final 14-day holdout: actual vs forecast")
chart = holdout.set_index("timestamp")[[
    "actual_mw", "model_forecast_mw", "seasonal_naive_mw"
]]
st.line_chart(chart)

st.subheader("Expanding-window backtest")
backtest_path = Path("reports/backtest_results.csv")
backtest = pd.read_csv(backtest_path)
st.dataframe(backtest, use_container_width=True)
st.download_button(
    "Download holdout predictions", holdout.to_csv(index=False).encode("utf-8"),
    file_name="energy_holdout_predictions.csv", mime="text/csv",
)

st.info(
    "Forecast results use synthetic data. In production, future weather must be a versioned "
    "forecast available at prediction time; do not use realized future weather."
)
