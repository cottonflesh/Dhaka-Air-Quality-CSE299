"""Hourly-window forecasting code (from Week 8), generalised for Week 10.

Changes from week8/src/forecast_core.py:
- `make_windows` takes a `split_of(year)` function, so uploaded datasets can be
  scored across all their years, not only the fixed 2022/2023/2024 split.
- `station_code` falls back to BARC's code for station names the models never saw.
- `forecast_many` predicts all windows in one model call (much faster to score).
The features and saved models are unchanged, so Week 8 results still apply.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

CONTEXT_HOURS = 168
HORIZONS = (24, 168)
STATION_NAMES = {"BARC": 0, "Darussalam": 1, "DoE": 2}
DEFAULT_STATION_CODE = STATION_NAMES["BARC"]


@dataclass
class Window:
    station: str
    origin: pd.Timestamp
    split: str
    history: np.ndarray  # always 168 past hours, already filled from past only
    actual: np.ndarray  # 24/168 future hours, missing values retained as nan


def week8_split(year: int) -> str | None:
    return "train" if year <= 2022 else "validation" if year == 2023 else "test" if year == 2024 else None


def station_code(station: str) -> int:
    return STATION_NAMES.get(station, DEFAULT_STATION_CODE)


def to_series_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Location/DateTime/PM2.5 frame -> station/time/pm25 with one row per station-hour."""
    df = pd.DataFrame({
        "station": frame["Location"].astype(str).str.strip(),
        "time": pd.to_datetime(frame["DateTime"], errors="coerce").dt.floor("h"),
        "pm25": pd.to_numeric(frame["PM2.5"], errors="coerce"),
    })
    df.loc[~df.pm25.between(0, 1000), "pm25"] = np.nan
    df = df.dropna(subset=["time"]).sort_values(["station", "time", "pm25"], na_position="first")
    return df.drop_duplicates(["station", "time"], keep="last").reset_index(drop=True)


def hourly_series(data: pd.DataFrame, station: str) -> pd.Series:
    group = data[data.station == station]
    if group.empty:
        return pd.Series(dtype=float)
    return group.set_index("time").pm25.sort_index().asfreq("h")


def make_windows(data: pd.DataFrame, horizon: int, min_history: float = .70, min_target: float = .70,
                 split_of: Callable[[int], str | None] = week8_split,
                 stations: list[str] | None = None) -> tuple[list[Window], pd.DataFrame]:
    """Daily origins at 23:00. A window is skipped when its target hours fall in two
    different splits; future values are never filled."""
    if horizon not in HORIZONS:
        raise ValueError("Horizon must be 24 or 168 hours")
    windows, coverage = [], []
    for station in stations or sorted(data.station.unique()):
        series = hourly_series(data, station)
        if series.empty:
            continue
        coverage.append({"Station": station, "Hours": len(series),
                         "ObservedPM25": int(series.notna().sum()),
                         "Coverage": round(float(series.notna().mean()), 4)})
        vals = series.to_numpy(dtype=float)
        dates = series.index
        for idx in np.flatnonzero(dates.hour == 23):
            if idx + horizon >= len(vals) or idx < CONTEXT_HOURS - 1:
                continue
            split = split_of(dates[idx + 1].year)
            if split is None or split != split_of(dates[idx + horizon].year):
                continue
            raw_history = vals[idx - CONTEXT_HOURS + 1:idx + 1].copy()
            actual = vals[idx + 1:idx + horizon + 1].copy()
            if (np.isfinite(raw_history).mean() < min_history or
                    np.isfinite(actual).mean() < min_target or
                    not np.isfinite(raw_history[-1])):
                continue
            history = pd.Series(raw_history).ffill().bfill().to_numpy(dtype=float)
            if np.isfinite(history).all():
                windows.append(Window(station, dates[idx], split, history, actual))
    return windows, pd.DataFrame(coverage)


def sample_windows(windows: list[Window], split: str, per_station: int = 0) -> list[Window]:
    chosen = [w for w in windows if w.split == split]
    if per_station <= 0:
        return chosen
    sampled = []
    for station in sorted({w.station for w in chosen}):
        group = [w for w in chosen if w.station == station]
        ids = np.linspace(0, len(group) - 1, min(per_station, len(group)), dtype=int)
        sampled.extend(group[int(i)] for i in ids)
    return sorted(sampled, key=lambda w: (w.station, w.origin))


def baseline(history: np.ndarray, horizon: int, method: str) -> np.ndarray:
    if method == "Persistence":
        return np.full(horizon, float(history[-1]))
    if method == "Daily repeat":
        return np.tile(history[-24:], int(np.ceil(horizon / 24)))[:horizon]
    raise ValueError("Unknown baseline")


def fill_history(raw: list[float | None] | np.ndarray) -> np.ndarray:
    """Fill gaps in a 168-hour history using only the history itself."""
    values = np.array([np.nan if v is None else v for v in raw], dtype=float)
    return pd.Series(values).ffill().bfill().to_numpy(dtype=float)


def build_features(history: np.ndarray, station: str, origin: pd.Timestamp,
                   horizon: int) -> pd.DataFrame:
    """Lead-aware supervised forecasting: each future hour is a separate input row.

    No future measurement, actual weather or other unavailable input is used.
    """
    hist = np.asarray(history, dtype=float)
    if hist.shape != (CONTEXT_HOURS,) or not np.isfinite(hist).all():
        raise ValueError("Need exactly 168 valid historical PM2.5 values")
    leads = np.arange(1, horizon + 1)
    future = origin + pd.to_timedelta(leads, unit="h")
    daypos = (leads - 1) % 24
    summary = {}
    for hours in (6, 24, 72, 168):
        recent = hist[-hours:]
        summary[f"mean_{hours}h"] = float(np.mean(recent))
        summary[f"std_{hours}h"] = float(np.std(recent))
        summary[f"max_{hours}h"] = float(np.max(recent))
        summary[f"min_{hours}h"] = float(np.min(recent))
    feats = pd.DataFrame({
        "station_code": np.full(horizon, station_code(station)),
        "lead_hour": leads,
        "lead_day": (leads - 1) // 24,
        "hour_sin": np.sin(2 * np.pi * future.hour.to_numpy() / 24),
        "hour_cos": np.cos(2 * np.pi * future.hour.to_numpy() / 24),
        "month_sin": np.sin(2 * np.pi * future.month.to_numpy() / 12),
        "month_cos": np.cos(2 * np.pi * future.month.to_numpy() / 12),
        "dow_sin": np.sin(2 * np.pi * future.dayofweek.to_numpy() / 7),
        "dow_cos": np.cos(2 * np.pi * future.dayofweek.to_numpy() / 7),
        "recent_pm25": np.full(horizon, hist[-1]),
        "lag_1h": np.full(horizon, hist[-2]),
        "lag_3h": np.full(horizon, hist[-4]),
        "lag_6h": np.full(horizon, hist[-7]),
        "lag_24h": np.full(horizon, hist[-25]),
        "lag_48h": np.full(horizon, hist[-49]),
        "last_day_same_hour": hist[-24:][daypos],
        "last_week_same_hour": hist[-168:-144][daypos],
        "trend_24h": np.full(horizon, np.mean(hist[-24:]) - np.mean(hist[-48:-24])),
    })
    for key, value in summary.items():
        feats[key] = value
    return feats


def forecast_ml(model, history: np.ndarray, station: str, origin: pd.Timestamp,
                horizon: int) -> np.ndarray:
    features = build_features(history, station, origin, horizon)
    return np.maximum(0, np.asarray(model.predict(features), dtype=float).reshape(-1))


def forecast_many(model, windows: list[Window], horizon: int) -> list[np.ndarray]:
    """Predict every window with one model call."""
    if not windows:
        return []
    features = pd.concat([build_features(w.history, w.station, w.origin, horizon) for w in windows],
                         ignore_index=True)
    predicted = np.maximum(0, np.asarray(model.predict(features), dtype=float))
    return list(predicted.reshape(len(windows), horizon))
