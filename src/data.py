from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


REQUIRED_COLUMNS = {"ObjectID", "DateTime", "P_in", "P_out"}


def _parse_number(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    text = text.mask(text.str.lower().isin(["", "null", "none", "nan"]))
    text = text.str.replace(" ", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")


def load_station_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing required columns: {', '.join(sorted(missing))}")

    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    if df["DateTime"].isna().any():
        raise ValueError(f"{path.name}: contains invalid DateTime values")
    df = df.drop_duplicates("DateTime", keep="last").sort_values("DateTime")

    match = re.search(r"КС-(\d+)", path.name)
    station_id = f"КС-{match.group(1)}" if match else path.stem
    df["station_id"] = station_id
    df["P_in"] = _parse_number(df["P_in"])
    df["P_out"] = _parse_number(df["P_out"])

    for column in df.columns:
        if column not in {"ObjectID", "DateTime", "station_id", "P_in", "P_out"}:
            df[column] = _parse_number(df[column])

    df = df.set_index("DateTime")
    df["P_in"] = df["P_in"].interpolate(method="time", limit=2).ffill().bfill()
    df["P_out"] = df["P_out"].interpolate(method="time", limit=2).ffill().bfill()

    if df["P_in"].isna().all() or df["P_out"].isna().all():
        raise ValueError(f"{path.name}: target pressure column has no valid values")
    df = df.reset_index()
    return df


def load_all_stations(data_dir: Path) -> pd.DataFrame:
    paths = sorted(data_dir.glob("КС-*P_in_out.csv"))
    if len(paths) != 4:
        raise ValueError(
            f"Expected 4 station CSV files, found {len(paths)}. "
            f"Place КС-15P_in_out.csv, КС-16P_in_out.csv, КС-17P_in_out.csv and КС-19P_in_out.csv in {data_dir}"
        )
    frames = [load_station_csv(path) for path in paths]
    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(["station_id", "DateTime"]).reset_index(drop=True)


def hourly_grid(data: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for station_id, station_data in data.groupby("station_id"):
        indexed = station_data.set_index("DateTime").sort_index()
        hourly = indexed.resample("h").mean(numeric_only=True)
        hourly["station_id"] = station_id
        hourly["P_in"] = hourly["P_in"].interpolate(method="time", limit=2).ffill().bfill()
        hourly["P_out"] = hourly["P_out"].interpolate(method="time", limit=2).ffill().bfill()
        frames.append(hourly.reset_index())
    return pd.concat(frames, ignore_index=True).sort_values(["station_id", "DateTime"])
