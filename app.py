"""Русскоязычная панель прогнозирования спроса на электроэнергию."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Прогноз энергопотребления", page_icon="⚡", layout="wide")

st.sidebar.title("Настройки интерфейса")
theme = st.sidebar.radio("Цветовая тема", ["Светлая", "Тёмная"], horizontal=True)
if theme == "Светлая":
    background, foreground, panel, border = "#FFFFFF", "#172033", "#F4F7FB", "#DCE3EC"
else:
    background, foreground, panel, border = "#111827", "#F3F4F6", "#1F2937", "#374151"

st.markdown(
    f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {{
        background: {background} !important; color: {foreground} !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        background: {panel} !important; border-right: 1px solid {border};
    }}
    [data-testid="stHeader"] {{ background: {background} !important; }}
    [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"], label, p, h1, h2, h3 {{
        color: {foreground} !important;
    }}
    [data-testid="stMetric"], [data-testid="stDataFrame"] {{
        border: 1px solid {border}; border-radius: 12px; padding: 8px;
        background: {panel};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ Прогнозирование энергопотребления")
st.caption("Почасовая нагрузка · рекурсивный прогноз · проверка на исторических периодах")

metrics_path = Path("reports/metrics.json")
history_path = Path("data/energy_history.csv")
forecast_path = Path("reports/holdout_forecast.csv")
backtest_path = Path("reports/backtest_results.csv")
if not all(path.exists() for path in (metrics_path, history_path, forecast_path, backtest_path)):
    st.warning("Отчёты ещё не созданы. Выполни команду обучения из README.md.")
    st.stop()

metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
history = pd.read_csv(history_path, parse_dates=["timestamp"])
holdout = pd.read_csv(forecast_path, parse_dates=["timestamp"])
model_metrics = metadata["holdout_model_metrics"]
baseline_metrics = metadata["holdout_seasonal_naive_metrics"]

improvement = (1 - model_metrics["mae"] / max(baseline_metrics["mae"], 1e-8)) * 100
a, b, c, d = st.columns(4)
model_labels = {
    "hist_gradient_boosting": "Градиентный бустинг",
    "random_forest": "Случайный лес",
}
a.metric("Выбранная модель", model_labels.get(metadata["selected_model"], metadata["selected_model"]))
b.metric("MAE модели", f'{model_metrics["mae"]:.1f} МВт')
c.metric("MAE сезонного baseline", f'{baseline_metrics["mae"]:.1f} МВт')
d.metric("Изменение MAE к baseline", f"{improvement:+.1f}%")

st.subheader("Историческая нагрузка")
st.line_chart(history.set_index("timestamp")["load_mw"].tail(24 * 14).rename("Нагрузка, МВт"))

st.subheader("Финальная проверка: фактическая нагрузка и прогноз")
chart = holdout.set_index("timestamp")[[
    "actual_mw", "model_forecast_mw", "seasonal_naive_mw"
]].rename(columns={
    "actual_mw": "Факт, МВт",
    "model_forecast_mw": "Прогноз модели, МВт",
    "seasonal_naive_mw": "Сезонный прогноз, МВт",
})
st.line_chart(chart)

st.subheader("Метрики финального периода")
metrics_table = pd.DataFrame([
    {
        "Метрика": {
            "mae": "MAE — средняя абсолютная ошибка",
            "rmse": "RMSE — корень из среднеквадратичной ошибки",
            "smape_pct": "sMAPE — симметричная ошибка, %",
            "wape_pct": "WAPE — взвешенная абсолютная ошибка, %",
        }[name],
        "Модель": model_metrics[name],
        "Сезонный прогноз": baseline_metrics[name],
    }
    for name in ["mae", "rmse", "smape_pct", "wape_pct"]
])
st.dataframe(metrics_table.round(3), use_container_width=True)

st.subheader("Результаты временного backtesting")
backtest = pd.read_csv(backtest_path)
backtest = backtest.rename(columns={
    "fold": "Период", "model": "Модель", "train_end": "Конец обучения",
    "mae": "MAE", "rmse": "RMSE", "smape_pct": "sMAPE, %",
    "wape_pct": "WAPE, %",
})
model_labels = {
    "hist_gradient_boosting": "Градиентный бустинг",
    "random_forest": "Случайный лес",
    "seasonal_naive": "Сезонный прогноз",
}
backtest["Модель"] = backtest["Модель"].map(model_labels).fillna(backtest["Модель"])
st.dataframe(backtest, use_container_width=True)

st.download_button(
    "Скачать прогнозы на финальном периоде",
    holdout.to_csv(index=False).encode("utf-8"),
    file_name="Прогноз_нагрузки.csv",
    mime="text/csv",
)

st.info(
    "Данные синтетические. В рабочей системе будущая температура должна поступать из "
    "погодного прогноза, сохранённого на момент расчёта, а не из фактических будущих наблюдений."
)
