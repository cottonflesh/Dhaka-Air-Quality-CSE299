"""Model services: next-hour predictor (Week 6/7) and 24h/7-day forecasts (Week 8)."""
from __future__ import annotations

import math
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config
from .forecast_core import (CONTEXT_HOURS, HORIZONS, Window, baseline, fill_history, forecast_ml,
                            forecast_many, hourly_series, make_windows, sample_windows, station_code,
                            to_series_frame)

METHODS = ("Gradient boosting", "Daily repeat", "Persistence")

# Request field -> model feature column for the next-hour Random Forest.
NEXT_HOUR_FIELDS = {
    "pm25_current": "PM25_Current", "pm25_lag_1h": "PM25_Lag_1h", "pm25_lag_3h": "PM25_Lag_3h",
    "pm25_lag_6h": "PM25_Lag_6h", "pm25_lag_24h": "PM25_Lag_24h", "pm10": "PM10",
    "temperature": "Temperature", "humidity": "Humidity", "wind_speed": "WindSpeed",
    "wind_direction": "WindDirection", "co": "CO", "no": "NO", "no2": "NO2", "nox": "NOX",
    "so2": "SO2", "o3": "O3", "pressure": "Pressure", "solar_radiation": "SolarRadiation", "rain": "Rain",
}
# Sensible what-if ranges for the sensitivity sweep.
SWEEP_RANGES = {
    "pm25_current": (0, 400), "pm25_lag_1h": (0, 400), "pm25_lag_24h": (0, 400), "pm10": (0, 600),
    "temperature": (5, 40), "humidity": (10, 100), "wind_speed": (0, 8), "wind_direction": (0, 360),
    "no2": (0, 150), "so2": (0, 80), "co": (0, 10), "o3": (0, 120), "rain": (0, 30),
}


class ModelUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# AQI interpretation
# ---------------------------------------------------------------------------

def pm25_subindex(pm25: float) -> tuple[int, str]:
    """Indicative PM2.5 sub-index using 2024 U.S. EPA breakpoints.

    Official PM2.5 AQI uses a 24-hour mean; this is an interpretation aid only.
    """
    c = max(0.0, math.floor(float(pm25) * 10.0) / 10.0)
    bands = [
        (0.0, 9.0, 0, 50, "Good"),
        (9.1, 35.4, 51, 100, "Moderate"),
        (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
        (55.5, 125.4, 151, 200, "Unhealthy"),
        (125.5, 225.4, 201, 300, "Very Unhealthy"),
        (225.5, 325.4, 301, 500, "Hazardous"),
    ]
    for c_lo, c_hi, i_lo, i_hi, label in bands:
        if c <= c_hi:
            return int(round(((i_hi - i_lo) / (c_hi - c_lo)) * (c - c_lo) + i_lo)), label
    return 500, "Hazardous"


# ---------------------------------------------------------------------------
# Next-hour Random Forest
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def next_hour_bundle() -> dict:
    if not config.NEXT_HOUR_MODEL_PATH.exists():
        raise ModelUnavailable(f"Missing model file: {config.NEXT_HOUR_MODEL_PATH.relative_to(config.REPO)}")
    return joblib.load(config.NEXT_HOUR_MODEL_PATH)


def next_hour_rows(location: str, when: pd.Timestamp, values: dict, sweep: tuple[str, list[float]] | None = None
                   ) -> pd.DataFrame:
    bundle = next_hour_bundle()
    base = {"Location": location.strip() or "BARC"}
    for field, column in NEXT_HOUR_FIELDS.items():
        value = values.get(field)
        base[column] = np.nan if value is None else float(value)
    base.update({
        "Month": when.month, "Day": when.day, "Hour": when.hour, "DayOfWeek": when.dayofweek,
        "Hour_Sin": np.sin(2 * np.pi * when.hour / 24), "Hour_Cos": np.cos(2 * np.pi * when.hour / 24),
        "Month_Sin": np.sin(2 * np.pi * when.month / 12), "Month_Cos": np.cos(2 * np.pi * when.month / 12),
    })
    frame = pd.DataFrame([base])
    if sweep:
        field, grid = sweep
        frame = pd.concat([frame] * len(grid), ignore_index=True)
        frame[NEXT_HOUR_FIELDS[field]] = grid
    for column in bundle["feature_columns"]:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[bundle["feature_columns"]]


def predict_next_hour(location: str, when: pd.Timestamp, values: dict) -> dict:
    bundle = next_hour_bundle()
    prediction = max(0.0, float(bundle["model"].predict(next_hour_rows(location, when, values))[0]))
    subindex, category = pm25_subindex(prediction)
    return {
        "predicted_pm25_next_hour": round(prediction, 2),
        "indicative_pm25_subindex": subindex, "category": category,
        "official_aqi_note": "Indicative PM2.5 sub-index only. Official PM2.5 AQI uses the 24-hour mean; "
                             "this model forecasts one hour ahead.",
        "model": bundle.get("best_model_name", "Random Forest"),
        "target": bundle.get("target", "PM2.5 one hour ahead"), "split": bundle.get("split"),
    }


def sensitivity(location: str, when: pd.Timestamp, values: dict, field: str, steps: int = 25) -> dict:
    """What-if sweep: vary one input across a range, keep the rest fixed."""
    if field not in SWEEP_RANGES:
        raise ValueError(f"field must be one of: {', '.join(SWEEP_RANGES)}")
    low, high = SWEEP_RANGES[field]
    grid = np.linspace(low, high, max(5, min(int(steps), 60))).round(2).tolist()
    predictions = next_hour_bundle()["model"].predict(next_hour_rows(location, when, values, (field, grid)))
    current = values.get(field)
    return {
        "field": field, "values": grid,
        "predictions": [round(max(0.0, float(p)), 2) for p in predictions],
        "current_value": current,
        "current_prediction": predict_next_hour(location, when, values)["predicted_pm25_next_hour"],
        "note": "Other inputs stay as entered. Tree models respond in steps, and inputs that rarely "
                "mattered in training (see feature importance) barely move the forecast.",
    }


def feature_importance(top: int = 12) -> list[dict]:
    table = pd.read_csv(config.WEEK6_OUTPUTS / "feature_importance.csv").head(top)
    return [{"feature": f.replace("numeric__", "").replace("categorical__", ""), "importance": round(float(i), 4)}
            for f, i in zip(table["Feature"], table["Importance"])]


# ---------------------------------------------------------------------------
# 24-hour and 7-day forecasts
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def forecast_model(horizon: int):
    path = config.FORECAST_MODEL_DIR / f"pm25_{horizon}h_gradient_boosting.joblib"
    if not path.exists():
        raise ModelUnavailable(f"Missing model file: {path.relative_to(config.REPO)}. Run week8/src/train_evaluate.py.")
    bundle = joblib.load(path)
    if bundle.get("horizon") != horizon or bundle.get("context_hours") != CONTEXT_HOURS:
        raise ModelUnavailable("Saved forecast model has an incompatible horizon or history length.")
    return bundle["model"]


def forecast_models_status() -> dict:
    status = {}
    for horizon in HORIZONS:
        try:
            forecast_model(horizon)
            status[f"model_{horizon}h_loaded"] = True
        except ModelUnavailable:
            status[f"model_{horizon}h_loaded"] = False
    return status


def check_history(raw: list[float | None]) -> np.ndarray:
    values = np.array([np.nan if v is None else v for v in raw], dtype=float)
    if len(values) != CONTEXT_HOURS:
        raise ValueError(f"Provide exactly {CONTEXT_HOURS} hourly readings")
    if np.any(np.isfinite(values) & ((values < 0) | (values > 1000))):
        raise ValueError("PM2.5 readings must be between 0 and 1000")
    if np.mean(np.isfinite(values)) < .7 or not np.isfinite(values[-1]):
        raise ValueError("At least 70% of the last 168 hours and the latest hour must have a reading")
    return fill_history(values)


def forecast(history: list[float | None], station: str, origin: pd.Timestamp, horizon: int,
             methods: list[str]) -> dict:
    if horizon not in HORIZONS:
        raise ValueError("Forecast must be 24 or 168 hours")
    if origin.hour != 23 or origin.minute or origin.second:
        raise ValueError("Forecast origin must be at 23:00 (the last hour of the day)")
    unknown = [m for m in methods if m not in METHODS]
    if unknown or not methods:
        raise ValueError(f"Methods must be among: {', '.join(METHODS)}")
    filled = check_history(history)
    results = {}
    for method in methods:
        if method == "Gradient boosting":
            values = forecast_ml(forecast_model(horizon), filled, station, origin, horizon)
        else:
            values = baseline(filled, horizon, method)
        results[method] = [round(float(v), 2) for v in np.maximum(0, values)]
    notes = ["Hourly PM2.5 forecasts in µg/m³. Not official AQI."]
    if station_code(station) == 0 and station != "BARC":
        notes.append(f"'{station}' was not in the training data; the model uses BARC's station code.")
    return {
        "station": station, "origin": origin.isoformat(), "horizon_hours": horizon, "unit": "µg/m³",
        "timestamps": [(origin + pd.Timedelta(hours=i)).isoformat() for i in range(1, horizon + 1)],
        "forecasts": results, "note": " ".join(notes),
    }


def history_window(frame: pd.DataFrame, station: str, day: pd.Timestamp, horizon: int = 168) -> dict:
    """The 168 measured hours ending at `day` 23:00 and, when present, the measured future."""
    data = to_series_frame(frame)
    series = hourly_series(data, station)
    if series.empty:
        raise ValueError(f"No PM2.5 data for station '{station}'")
    origin = day.normalize() + pd.Timedelta(hours=23)
    past_index = pd.date_range(end=origin, periods=CONTEXT_HOURS, freq="h")
    future_index = pd.date_range(start=origin + pd.Timedelta(hours=1), periods=horizon, freq="h")
    past = series.reindex(past_index)
    future = series.reindex(future_index)
    observed = past.notna()
    return {
        "station": station, "origin": origin.isoformat(),
        "history": [None if pd.isna(v) else round(float(v), 2) for v in past],
        "history_coverage_pct": round(100 * float(observed.mean()), 1),
        "latest_present": bool(observed.iloc[-1]),
        "actual": [None if pd.isna(v) else round(float(v), 2) for v in future],
        "actual_coverage_pct": round(100 * float(future.notna().mean()), 1),
        "first_day": series.index.min().date().isoformat(), "last_day": series.index.max().date().isoformat(),
    }


def evaluate(frame: pd.DataFrame, horizon: int, years: list[int] | None = None,
             max_origins_per_station: int = config.MAX_EVALUATION_ORIGINS_PER_STATION) -> dict:
    """Score the saved forecast model and both baselines on a dataset.

    Origins are daily at 23:00 with ≥70% of past and future hours measured; only
    measured future hours are scored, and every method is scored on the same hours.
    """
    if horizon not in HORIZONS:
        raise ValueError("horizon must be 24 or 168")
    wanted = set(years or [])
    split_of = (lambda year: "eval" if year in wanted else None) if wanted else (lambda year: "eval")
    data = to_series_frame(frame)
    windows, coverage = make_windows(data, horizon, split_of=split_of)
    windows = sample_windows(windows, "eval", max_origins_per_station)
    if not windows:
        raise ValueError("No forecast windows: each needs 168 past hours and the next "
                         f"{horizon} hours with at least 70% of PM2.5 readings present.")

    predictions = {
        "Gradient boosting": forecast_many(forecast_model(horizon), windows, horizon),
        "Persistence": [baseline(w.history, horizon, "Persistence") for w in windows],
        "Daily repeat": [baseline(w.history, horizon, "Daily repeat") for w in windows],
    }
    actual = np.stack([w.actual for w in windows])
    mask = np.isfinite(actual)
    stations = np.array([w.station for w in windows])

    def scores(pred: np.ndarray, rows: np.ndarray) -> dict:
        diff = (pred[rows] - actual[rows])[mask[rows]]
        return {"MAE": round(float(np.mean(np.abs(diff))), 3), "RMSE": round(float(np.sqrt(np.mean(diff ** 2))), 3),
                "Hours": int(diff.size)}

    every = np.ones(len(windows), dtype=bool)
    overall, by_station, lead = [], [], {}
    for method, values in predictions.items():
        pred = np.stack(values)
        overall.append({"Model": method, **scores(pred, every)})
        for name in sorted(set(stations)):
            by_station.append({"Station": name, "Model": method, **scores(pred, stations == name)})
        err = np.where(mask, np.abs(pred - actual), np.nan)
        with np.errstate(invalid="ignore"):
            lead[method] = [None if not np.isfinite(v) else round(float(v), 3) for v in np.nanmean(err, axis=0)]
    overall.sort(key=lambda r: r["RMSE"])
    return {
        "horizon": horizon, "origins": len(windows), "stations": sorted(set(stations)),
        "years": sorted(wanted) if wanted else "all",
        "first_origin": min(w.origin for w in windows).isoformat(),
        "last_origin": max(w.origin for w in windows).isoformat(),
        "overall": overall, "by_station": by_station,
        "lead_hours": list(range(1, horizon + 1)), "lead_mae": lead,
        "coverage": coverage.to_dict(orient="records"),
        "note": "Scored on measured future hours only. Daily origins overlap for 7-day forecasts, "
                "so scored hours are not independent.",
    }
