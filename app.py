"""Русскоязычная панель прогнозирования спроса на электроэнергию."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


def apply_dashboard_style(project_name: str, icon: str) -> str:
    """Настройка темы, фирменной панели и навигации."""
    st.sidebar.markdown(
        f'<div class="brand-lockup"><div class="brand-mark">{icon}</div>'
        f'<div><div class="brand-name">DATA LAB</div>'
        f'<div class="brand-caption">{project_name}</div></div></div>',
        unsafe_allow_html=True,
    )
    theme = st.sidebar.radio(
        "Цветовая тема",
        ["Светлая", "Тёмная"],
        horizontal=True,
        key="dashboard_theme",
    )
    if theme == "Светлая":
        palette = {
            "__BG__": "#F3F6FB",
            "__FG__": "#18243A",
            "__CARD__": "#FFFFFF",
            "__SIDE__": "#EAF0F8",
            "__BORDER__": "#DFE7F1",
            "__MUTED__": "#718096",
            "__SOFT__": "#E8F0FB",
        }
    else:
        palette = {
            "__BG__": "#0B1220",
            "__FG__": "#ECF2FF",
            "__CARD__": "#121D30",
            "__SIDE__": "#0D1728",
            "__BORDER__": "#26354D",
            "__MUTED__": "#9AABC4",
            "__SOFT__": "#1A2B45",
        }
    css = """
    <style>
    :root {
      --bg: __BG__; --fg: __FG__; --card: __CARD__; --side: __SIDE__;
      --border: __BORDER__; --muted: __MUTED__; --soft: __SOFT__;
      --accent: #4F8DF7; --accent2: #78B8FF;
    }
    .stApp, [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--fg); }
    [data-testid="stAppViewContainer"] .main .block-container {
      max-width: 1480px; padding-top: 1.8rem; padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--border); }
    [data-testid="stSidebar"] > div:first-child { background: var(--side); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong, label, .stCaption {
      color: var(--fg);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--fg); }
    [data-testid="stSidebar"] label { color: var(--muted) !important; font-weight: 600; }
    h1, h2, h3 { color: var(--fg); letter-spacing: -0.035em; }
    [data-testid="stMetric"] {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 17px; padding: 17px 19px; min-height: 112px;
      box-shadow: 0 5px 18px rgba(20, 42, 75, 0.035);
    }
    [data-testid="stMetricLabel"] p {
      color: var(--muted) !important; font-size: 0.82rem; font-weight: 650;
    }
    [data-testid="stMetricValue"] { color: var(--fg) !important; font-weight: 780; }
    [data-testid="stMetricDelta"] { font-size: 0.78rem; }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
      border: 1px solid var(--border); border-radius: 14px; overflow: hidden;
    }
    [data-testid="stFileUploader"], [data-testid="stAlert"] { border-radius: 14px; }
    div[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {
      background: var(--card); color: var(--fg); border-color: var(--border);
    }
    [data-testid="stRadio"] > div { gap: 0.35rem; }
    [data-testid="stRadio"] label {
      background: var(--card); border: 1px solid var(--border);
      padding: 0.35rem 0.65rem; border-radius: 10px;
    }
    .stButton button, .stDownloadButton button {
      border-radius: 11px; border: 1px solid #4F8DF7;
      background: #4F8DF7; color: white; font-weight: 650;
      padding: 0.55rem 1rem;
    }
    .stButton button:hover, .stDownloadButton button:hover {
      background: #3478E5; border-color: #3478E5; color: white;
    }
    .brand-lockup { display:flex; align-items:center; gap:11px; padding: 8px 2px 22px; }
    .brand-mark {
      width:42px; height:42px; display:flex; align-items:center; justify-content:center;
      border-radius:13px; background:linear-gradient(145deg,#4F8DF7,#83B9FF);
      color:#fff; font-size:21px; box-shadow:0 7px 16px rgba(79,141,247,.25);
    }
    .brand-name { color:var(--fg); font-weight:850; letter-spacing:.12em; font-size:13px; }
    .brand-caption { color:var(--muted); font-size:11px; margin-top:2px; }
    .hero {
      display:flex; align-items:center; justify-content:space-between; gap:24px;
      padding:27px 31px; border-radius:22px; margin:4px 0 25px;
      color:#fff; background:linear-gradient(115deg,#10203B 0%,#1D3D68 62%,#28558D 100%);
      box-shadow:0 13px 30px rgba(18,45,82,.16);
    }
    .hero-kicker { color:#9CC7FF; font-size:11px; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .hero-title { color:#fff; font-size:29px; line-height:1.16; font-weight:800; letter-spacing:-.04em; margin:8px 0 7px; }
    .hero-subtitle { color:#D5E4F8; font-size:13px; line-height:1.55; max-width:760px; }
    .hero-icon {
      min-width:68px; width:68px; height:68px; border-radius:21px;
      display:flex; align-items:center; justify-content:center; font-size:31px;
      background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18);
    }
    .section-heading { margin:8px 0 14px; }
    .section-kicker { color:var(--accent); font-size:10px; font-weight:850; letter-spacing:.14em; text-transform:uppercase; }
    .section-title { color:var(--fg); font-size:21px; font-weight:780; letter-spacing:-.03em; margin:4px 0 2px; }
    .section-caption { color:var(--muted); font-size:12px; }
    .soft-note {
      background:var(--soft); border:1px solid var(--border); border-radius:14px;
      padding:13px 16px; color:var(--fg); font-size:12px; line-height:1.55;
    }
    div[data-testid="stVerticalBlock"] > div:has(> div.element-container .section-heading) { gap:0; }
    @media (max-width: 800px) {
      .hero { padding:22px; }
      .hero-title { font-size:23px; }
      .hero-icon { min-width:54px; width:54px; height:54px; }
    }
    </style>
    """
    for token, value in palette.items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)
    st.sidebar.markdown("---")
    st.sidebar.caption("ПОРТФОЛИО · DATA SCIENCE")
    return theme


def render_hero(kicker: str, title: str, subtitle: str, icon: str) -> None:
    st.markdown(
        f'<div class="hero"><div><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div><div class="hero-subtitle">{subtitle}</div>'
        f'</div><div class="hero-icon">{icon}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(title: str, caption: str, kicker: str = "АНАЛИТИКА") -> None:
    st.markdown(
        f'<div class="section-heading"><div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div><div class="section-caption">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def render_metrics(items: list[tuple[str, str, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        with column:
            st.metric(label, value, delta)


st.set_page_config(page_title="Прогноз энергопотребления", page_icon="⚡", layout="wide")
apply_dashboard_style("Energy Forecast", "⚡")
render_hero(
    "ENERGY  /  TIME SERIES",
    "Прогнозирование энергопотребления",
    "Почасовая нагрузка, рекурсивный прогноз и честная проверка на будущих периодах",
    "⚡",
)

# Автоматическая подготовка демонстрационных артефактов при первом запуске в облаке.
_required_artifacts = ["reports/metrics.json","data/energy_history.csv","reports/holdout_forecast.csv","reports/backtest_results.csv"]
if not all(Path(path).exists() for path in _required_artifacts):
    try:
        with st.spinner("Создаём почасовую историю и обучаем модель прогноза нагрузки…"):
            from energy_forecasting.train import run_training
            run_training(years=1, seed=42)
    except Exception as error:
        st.error("Не удалось автоматически подготовить демонстрационную модель.")
        st.exception(error)
        st.stop()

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
backtest = pd.read_csv(backtest_path)
model_metrics = metadata["holdout_model_metrics"]
baseline_metrics = metadata["holdout_seasonal_naive_metrics"]
improvement = (1 - model_metrics["mae"] / max(baseline_metrics["mae"], 1e-8)) * 100
model_labels = {
    "hist_gradient_boosting": "Градиентный бустинг",
    "random_forest": "Случайный лес",
    "seasonal_naive": "Сезонный прогноз",
}
selected_model = model_labels.get(metadata["selected_model"], metadata["selected_model"])
st.sidebar.markdown("### Модель")
st.sidebar.write(f"**{selected_model}**")
section = st.sidebar.radio(
    "РАЗДЕЛ",
    ["Обзор", "Качество прогноза", "Backtesting"],
    label_visibility="collapsed",
)
backtest = backtest.rename(columns={
    "fold": "Период", "model": "Модель", "train_end": "Конец обучения",
    "mae": "MAE", "rmse": "RMSE", "smape_pct": "sMAPE, %",
    "wape_pct": "WAPE, %",
})
backtest["Модель"] = backtest["Модель"].map(model_labels).fillna(backtest["Модель"])

if section == "Обзор":
    section_heading("Сводка прогноза", "Результат на отложенном финальном периоде относительно сезонного baseline")
    render_metrics([
        ("Выбранная модель", selected_model, None),
        ("MAE модели", f'{model_metrics["mae"]:.1f} МВт', None),
        ("MAE baseline", f'{baseline_metrics["mae"]:.1f} МВт', None),
        ("Изменение MAE", f"{improvement:+.1f}%", "к сезонному baseline"),
    ])
    st.markdown("")
    section_heading("Историческая нагрузка", "Последние 14 дней наблюдений · почасовые значения", "ИСТОРИЧЕСКИЕ ДАННЫЕ")
    st.line_chart(history.set_index("timestamp")["load_mw"].tail(24 * 14).rename("Нагрузка, МВт"))
    section_heading("Факт и прогноз", "Сравнение модели, сезонного baseline и реальной нагрузки", "ОТЛОЖЕННЫЙ ПЕРИОД")
    chart = holdout.set_index("timestamp")[[
        "actual_mw", "model_forecast_mw", "seasonal_naive_mw"
    ]].rename(columns={
        "actual_mw": "Факт, МВт",
        "model_forecast_mw": "Прогноз модели, МВт",
        "seasonal_naive_mw": "Сезонный прогноз, МВт",
    })
    st.line_chart(chart)
    st.download_button(
        "Скачать прогнозы на финальном периоде",
        holdout.to_csv(index=False).encode("utf-8"),
        file_name="Прогноз_нагрузки.csv",
        mime="text/csv",
    )

elif section == "Качество прогноза":
    section_heading("Метрики финального периода", "Меньше — лучше для всех приведённых метрик ошибки")
    metric_names = {
        "mae": "MAE — средняя абсолютная ошибка",
        "rmse": "RMSE — корень из среднеквадратичной ошибки",
        "smape_pct": "sMAPE — симметричная ошибка, %",
        "wape_pct": "WAPE — взвешенная абсолютная ошибка, %",
    }
    metrics_table = pd.DataFrame([
        {
            "Метрика": metric_names[name],
            "Модель": model_metrics[name],
            "Сезонный прогноз": baseline_metrics[name],
        }
        for name in metric_names
    ])
    st.dataframe(metrics_table.round(3), use_container_width=True, hide_index=True)
    left, right = st.columns(2, gap="large")
    with left:
        section_heading("Абсолютная ошибка", "Сравнение MAE на отложенном периоде", "СРАВНЕНИЕ")
        st.bar_chart(pd.Series({
            "Модель": model_metrics["mae"],
            "Сезонный прогноз": baseline_metrics["mae"],
        }, name="MAE, МВт"))
    with right:
        section_heading("Относительная ошибка", "WAPE для модели и baseline", "СРАВНЕНИЕ")
        st.bar_chart(pd.Series({
            "Модель": model_metrics["wape_pct"],
            "Сезонный прогноз": baseline_metrics["wape_pct"],
        }, name="WAPE, %"))
    st.info(
        "Финальный период не использовался для выбора модели. Это отдельная проверка "
        "способности прогноза работать на будущих наблюдениях."
    )

else:
    section_heading("Временной backtesting", "Последовательные временные разбиения без перемешивания будущего с прошлым")
    st.dataframe(backtest, use_container_width=True, hide_index=True)
    if {"Период", "Модель", "MAE"}.issubset(backtest.columns):
        pivot = backtest.pivot(index="Период", columns="Модель", values="MAE")
        st.line_chart(pivot)
    st.info(
        "Backtesting показывает устойчивость метрик на нескольких исторических срезах. "
        "Реальная эксплуатация также требует мониторинга сезонности и качества входных данных."
    )

st.markdown(
    '<div class="soft-note">Данные в проекте синтетические. В рабочей системе будущая '
    'температура должна поступать из прогноза погоды, сохранённого на момент расчёта, '
    'а не из фактических будущих наблюдений.</div>',
    unsafe_allow_html=True,
)
