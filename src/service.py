from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.data import hourly_grid, load_all_stations
from src.forecast import recursive_forecast
from src.model import load_bundle, metrics


STATION_CODES = {"КС-15": 15, "КС-16": 16, "КС-17": 17, "КС-19": 19}


def load_observed_readings(data_dir: Path, station_id: str) -> pd.DataFrame:
    observed = pd.read_csv(
        data_dir / f"{station_id}P_in_out.csv",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        usecols=["DateTime", "P_in", "P_out"],
    )
    observed["DateTime"] = pd.to_datetime(observed["DateTime"], errors="coerce")
    for column in ("P_in", "P_out"):
        values = observed[column].astype("string").str.strip()
        values = values.mask(values.str.lower().isin(["", "null", "none", "nan"]))
        observed[column] = pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce")
    return observed.dropna(subset=["DateTime"]).drop_duplicates("DateTime", keep="last")


class ForecastService:
    def __init__(self, data_dir: Path, model_path: Path, results_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.results_dir = results_dir.resolve()
        self.bundle = load_bundle(model_path.resolve())
        self.hourly = hourly_grid(load_all_stations(self.data_dir))
        self.observed = {
            station_id: load_observed_readings(self.data_dir, station_id)
            for station_id in STATION_CODES
        }
        self.test_predictions = self._load_test_predictions()

    def _load_test_predictions(self) -> pd.DataFrame:
        path = self.results_dir / "test_predictions.csv"
        if not path.exists():
            return pd.DataFrame()
        predictions = pd.read_csv(path, parse_dates=["datetime"])
        return predictions if "station_id" in predictions.columns else pd.DataFrame()

    def info(self) -> dict:
        station_ranges = {}
        for station_id, station in self.hourly.groupby("station_id"):
            first = pd.Timestamp(station["DateTime"].min()).normalize() + pd.Timedelta(days=1)
            last = pd.Timestamp(station["DateTime"].max()).normalize() + pd.Timedelta(days=1)
            station_ranges[station_id] = {
                "min_date": first.strftime("%Y-%m-%d"),
                "max_date": last.strftime("%Y-%m-%d"),
                "latest_observed_date": pd.Timestamp(station["DateTime"].max()).strftime("%Y-%m-%d"),
            }
        return {"stations": list(STATION_CODES), "ranges": station_ranges, "model_ready": True}

    def forecast(self, station_id: str, forecast_date: str) -> dict:
        if station_id not in STATION_CODES:
            raise ValueError("Unknown station. Choose КС-15, КС-16, КС-17, or КС-19.")
        try:
            target_day = date.fromisoformat(forecast_date)
        except ValueError as exc:
            raise ValueError("Date must use YYYY-MM-DD format.") from exc

        station = self.hourly[self.hourly["station_id"] == station_id].sort_values("DateTime").copy()
        date_range = self.info()["ranges"][station_id]
        if not date_range["min_date"] <= target_day.isoformat() <= date_range["max_date"]:
            raise ValueError(f"Choose a date between {date_range['min_date']} and {date_range['max_date']}.")

        start = pd.Timestamp(target_day)
        origin = start - pd.Timedelta(hours=1)
        station["station_code"] = STATION_CODES[station_id]
        forecast = recursive_forecast(
            station, origin, self.bundle.pin_model, self.bundle.pout_model,
            self.bundle.feature_columns,
        )

        observed = self.observed[station_id]
        observed = observed[
            (observed["DateTime"] >= start)
            & (observed["DateTime"] < start + pd.Timedelta(days=1))
        ].set_index("DateTime")

        origin_row = station.loc[station["DateTime"] == origin]
        baseline_pin = float(origin_row["P_in"].iloc[0]) if not origin_row.empty else None
        baseline_pout = float(origin_row["P_out"].iloc[0]) if not origin_row.empty else None
        hourly_by_time = station.set_index("DateTime")
        hourly_by_time = hourly_by_time.sort_index()
        hourly_by_time[["P_in", "P_out"]] = hourly_by_time[["P_in", "P_out"]].interpolate(
            method="time",
            limit_direction="both",
        )
        rows = []
        actual_pin, predicted_pin, baseline_pin_values = [], [], []
        actual_pout, predicted_pout, baseline_pout_values = [], [], []

        for item in forecast.itertuples(index=False):
            timestamp = pd.Timestamp(item.DateTime)
            actual = observed.loc[timestamp] if timestamp in observed.index else None
            pin_measured = None if actual is None or pd.isna(actual["P_in"]) else float(actual["P_in"])
            pout_measured = None if actual is None or pd.isna(actual["P_out"]) else float(actual["P_out"])
            hourly_actual = hourly_by_time.loc[timestamp] if timestamp in hourly_by_time.index else None
            pin_actual = pin_measured
            pout_actual = pout_measured
            if pin_actual is None and hourly_actual is not None and pd.notna(hourly_actual["P_in"]):
                pin_actual = float(hourly_actual["P_in"])
            if pout_actual is None and hourly_actual is not None and pd.notna(hourly_actual["P_out"]):
                pout_actual = float(hourly_actual["P_out"])
            is_interpolated = int(
                (pin_measured is None and pin_actual is not None)
                or (pout_measured is None and pout_actual is not None)
            )
            rows.append({
                "datetime": timestamp.strftime("%Y-%m-%d %H:%M"),
                "hour": timestamp.strftime("%H:%M"),
                "input_pressure": float(item.P_in),
                "output_pressure": float(item.P_out),
                "input_actual": pin_actual,
                "output_actual": pout_actual,
                "input_baseline": baseline_pin,
                "output_baseline": baseline_pout,
                "is_interpolated": is_interpolated,
            })
            if pin_measured is not None:
                actual_pin.append(pin_measured)
                predicted_pin.append(float(item.P_in))
                baseline_pin_values.append(baseline_pin)
            if pout_measured is not None:
                actual_pout.append(pout_measured)
                predicted_pout.append(float(item.P_out))
                baseline_pout_values.append(baseline_pout)

        daily = None
        if actual_pin and actual_pout:
            daily = {
                "input": metrics(actual_pin, predicted_pin),
                "output": metrics(actual_pout, predicted_pout),
                "observed_points": min(len(actual_pin), len(actual_pout)),
            }
            if baseline_pin_values and baseline_pout_values:
                daily["baseline"] = {
                    "input": metrics(actual_pin, baseline_pin_values),
                    "output": metrics(actual_pout, baseline_pout_values),
                }

        latest_reading_day = self.observed[station_id]["DateTime"].max().normalize()
        return {
            "station_id": station_id,
            "forecast_date": start.strftime("%Y-%m-%d"),
            "origin": origin.strftime("%Y-%m-%d %H:%M"),
            "is_future": start > latest_reading_day,
            "rows": rows,
            "daily_metrics": daily,
            "month_metrics": self._month_metrics(station_id, start),
        }

    def _month_metrics(self, station_id: str, start: pd.Timestamp) -> dict | None:
        if self.test_predictions.empty:
            return None
        month_start = start.replace(day=1)
        month_end = month_start + pd.offsets.MonthBegin(1)
        rows = self.test_predictions[
            (self.test_predictions["station_id"] == station_id)
            & (self.test_predictions["datetime"] >= month_start)
            & (self.test_predictions["datetime"] < month_end)
        ]
        if rows.empty:
            return None
        return {
            "input": metrics(rows["P_in_actual"], rows["P_in_pred"]),
            "output": metrics(rows["P_out_actual"], rows["P_out_pred"]),
            "observed_points": int(len(rows)),
        }
