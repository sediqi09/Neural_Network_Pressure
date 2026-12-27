from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.service import ForecastService


ROOT = Path(__file__).resolve().parent


@st.cache_resource
def get_service() -> ForecastService:
    return ForecastService(
        ROOT / "data",
        ROOT / "models" / "pressure_model.joblib",
        ROOT / "results",
    )


@st.cache_data(ttl="1h")
def get_forecast_v3(station_id: str, forecast_date: str) -> dict:
    return get_service().forecast(station_id, forecast_date)

if st.runtime.exists():
    st.set_page_config(
        page_title="Атлас давления",
        page_icon=":material/monitoring:",
        layout="wide",
    )
    
    st.title("Атлас давления")
    st.caption("Прогноз давления на компрессорных станциях на 24 часа")
    
    info = get_service().info()
    station_id = st.sidebar.selectbox("Станция", info["stations"], key="station")
    station_range = info["ranges"][station_id]
    
    forecast_date = st.sidebar.date_input(
        "День прогнозирования",
        value=date.fromisoformat(station_range["max_date"]),
        min_value=date.fromisoformat(station_range["min_date"]),
        max_value=date.fromisoformat(station_range["max_date"]),
        key=f"forecast_date_{station_id}",
    )
    
    if st.sidebar.button(
        "Построить прогноз",
        icon=":material/play_arrow:",
        type="primary",
        width="stretch",
    ):
        try:
            with st.spinner("Построение 24-часового прогноза..."):
                st.session_state.forecast_result = get_forecast_v3(
                    station_id,
                    forecast_date.isoformat(),
                )
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Не удалось построить прогноз: {exc}")
    
    result = st.session_state.get("forecast_result")
    if result is None:
        st.info("Выберите станцию и день прогнозирования, затем нажмите **Построить прогноз**.", title="Готово")
        st.stop()
    
    if result["station_id"] != station_id or result["forecast_date"] != forecast_date.isoformat():
        st.caption("Показан последний построенный прогноз.")
    
    rows = pd.DataFrame(result["rows"])
    chart_rows = rows.rename(columns={
        "datetime": "Время",
        "input_pressure": "Прогноз P_in",
        "output_pressure": "Прогноз P_out",
        "input_actual": "Факт P_in",
        "output_actual": "Факт P_out",
    })
    
    forecast_kind = "Будущий прогноз" if result["is_future"] else "Исторический день"
    st.markdown(f"### {station_id}  ·  {result['forecast_date']}  ·  {forecast_kind}")
    
    with st.container(horizontal=True):
        st.metric("P_in на 24-м часу", f"{rows.iloc[-1]['input_pressure']:.3f} бар", border=True)
        st.metric("P_out на 24-м часу", f"{rows.iloc[-1]['output_pressure']:.3f} бар", border=True)
        st.metric("Диапазон прогноза P_in", f"{rows['input_pressure'].max() - rows['input_pressure'].min():.3f} бар", border=True)
        st.metric("Диапазон прогноза P_out", f"{rows['output_pressure'].max() - rows['output_pressure'].min():.3f} бар", border=True)
    
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {},
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
            "dataset": {"source": chart_rows[
                ["Время", "Прогноз P_in", "Прогноз P_out", "Факт P_in", "Факт P_out"]
            ]},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "бар"},
            "series": [
                {"type": "line", "encode": {"x": "Время", "y": "Прогноз P_in"}},
                {"type": "line", "encode": {"x": "Время", "y": "Прогноз P_out"}},
                {"type": "scatter", "encode": {"x": "Время", "y": "Факт P_in"}, "symbolSize": 7},
                {"type": "scatter", "encode": {"x": "Время", "y": "Факт P_out"}, "symbolSize": 7},
            ],
        },
        height=430,
        alt=f"Почасовые прогнозы P_in и P_out и доступные наблюдения для станции {station_id}",
    )
    
    daily = result["daily_metrics"]
    if daily:
        st.subheader("Погрешность за день относительно наблюдений")
        input_col, output_col = st.columns(2)
        with input_col:
            st.markdown("**P_in**")
            st.metric("MAE", f"{daily['input']['MAE']:.3f} бар")
            st.metric("MAPE", f"{daily['input']['MAPE']:.3f}%")
        with output_col:
            st.markdown("**P_out**")
            st.metric("MAE", f"{daily['output']['MAE']:.3f} бар")
            st.metric("MAPE", f"{daily['output']['MAPE']:.3f}%")
    elif result["is_future"]:
        st.info("Для этого будущего дня нет наблюдаемых данных.")
    
    month = result["month_metrics"]
    if month:
        with st.expander("Ежемесячные показатели на отложенной выборке"):
            st.write({
                "P_in": month["input"],
                "P_out": month["output"],
                "observed_points": month["observed_points"],
            })
    
    st.subheader("Почасовой прогноз")
    for column in (
        "input_baseline",
        "output_baseline",
        "is_interpolated",
    ):
        if column not in rows.columns:
            rows[column] = 0 if column == "is_interpolated" else None
    display_rows = rows.rename(columns={
        "datetime": "Дата и время",
        "input_pressure": "Прогноз P_in",
        "output_pressure": "Прогноз P_out",
        "input_baseline": "P_in базовое",
        "output_baseline": "P_out базовое",
        "input_actual": "P_in",
        "output_actual": "P_out",
        "is_interpolated": "Интерполировано",
    })[[
        "Дата и время",
        "Прогноз P_in",
        "Прогноз P_out",
        "P_in базовое",
        "P_out базовое",
        "P_in",
        "P_out",
        "Интерполировано",
    ]]
    st.dataframe(
        display_rows,
        hide_index=True,
        width="stretch",
        alt="Почасовые прогнозы давления и наблюдения",
    )
    excel_csv = display_rows.to_csv(
        index=False,
        sep=",",
        decimal=".",
        float_format="%.3f",
    ).encode("utf-8-sig")
    st.download_button(
        "Экспорт CSV",
        data=excel_csv,
        file_name=f"{station_id}_{result['forecast_date']}_forecast.csv",
        mime="text/csv",
        icon=":material/download:",
    )
