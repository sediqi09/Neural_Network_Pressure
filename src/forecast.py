from __future__ import annotations

import pandas as pd


def recursive_forecast(
    station: pd.DataFrame,
    origin: pd.Timestamp,
    pin_model,
    pout_model,
    feature_columns: list[str],
) -> pd.DataFrame:
    history = station[station["DateTime"] <= origin].sort_values("DateTime").tail(168).copy()
    if history.empty:
        raise ValueError(f"Station {station['station_id'].iloc[0]} has no history at {origin}")

    forecast = []
    for step in range(1, 25):
        timestamp = origin + pd.Timedelta(hours=step)
        row = {
            "DateTime": timestamp,
            "station_id": station["station_id"].iloc[0],
            "hour": timestamp.hour,
            "dayofweek": timestamp.dayofweek,
            "month": timestamp.month,
            "dayofyear": timestamp.dayofyear,
            "station_code": station["station_code"].iloc[0] if "station_code" in station else 0,
        }
        for lag in (1, 2, 24, 48):
            lag_time = timestamp - pd.Timedelta(hours=lag)
            row[f"P_in_lag_{lag}"] = history.loc[history["DateTime"] == lag_time, "P_in"].iloc[-1] if (history["DateTime"] == lag_time).any() else history["P_in"].iloc[-1]
            row[f"P_out_lag_{lag}"] = history.loc[history["DateTime"] == lag_time, "P_out"].iloc[-1] if (history["DateTime"] == lag_time).any() else history["P_out"].iloc[-1]
        for window in (3, 6, 24):
            row[f"P_in_roll_mean_{window}"] = history["P_in"].tail(window).mean()
            row[f"P_out_roll_mean_{window}"] = history["P_out"].tail(window).mean()

        frame = pd.DataFrame([row]).reindex(columns=feature_columns)
        pin = float(pin_model.predict(frame)[0])
        pout = float(pout_model.predict(frame)[0])
        row["P_in"] = pin
        row["P_out"] = pout
        forecast.append(row)
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True).sort_values("DateTime")
    return pd.DataFrame(forecast)
