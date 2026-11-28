"""Week 9: historical dashboard and graphs.

The analysis functions take a DataFrame and return plain JSON-ready dicts, so
they can be tested without a web server and reused by the Week 10 app. The
router at the bottom exposes them over HTTP for the dashboard page.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

REPO = Path(__file__).resolve().parents[1]
DATA_PATH = REPO / "data" / "processed" / "Dhaka_CAMS_Cleaned_2012_2024.csv"
WEEK6_OUTPUTS = REPO / "week6" / "outputs"
WEEK8_OUTPUTS = REPO / "week8" / "outputs"

VARIABLES = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "Temperature", "Humidity", "WindSpeed"]
UNITS = {
    "PM2.5": "µg/m³", "PM10": "µg/m³", "NO2": "ppb", "SO2": "ppb", "CO": "ppm",
    "O3": "ppb", "Temperature": "°C", "Humidity": "%", "WindSpeed": "m/s",
}
STATION_ALIASES = {
    "BARC (Farmgate)": "BARC", "Darussalam (Mirpur)": "Darussalam",
    "DoE (Agargaon)": "DoE", "DOE": "DoE",
}
FREQUENCIES = {"day": ("D", "%Y-%m-%d"), "week": ("W-SUN", "%Y-%m-%d"), "month": ("MS", "%Y-%m")}
# A period's mean is shown only when enough of its hours were measured: 18 of 24 for
# a day (EPA's rule), a quarter for a week or month. A month with three readings
# would otherwise plot as a confident-looking spike.
MIN_PERIOD_COVERAGE = {"day": 0.75, "week": 0.25, "month": 0.25}

# U.S. EPA PM2.5 categories (2024 revision). They apply to a 24-hour mean, so the
# dashboard classifies daily means, never single hours.
AQI_CATEGORIES = [
    (9.0, "Good"),
    (35.4, "Moderate"),
    (55.4, "Unhealthy for Sensitive Groups"),
    (125.4, "Unhealthy"),
    (225.4, "Very Unhealthy"),
    (math.inf, "Hazardous"),
]
MIN_HOURS_FOR_DAILY_MEAN = 18  # EPA's 75% completeness rule for a 24-hour mean


# ---------------------------------------------------------------------------
# Loading and filtering
# ---------------------------------------------------------------------------

def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read a cleaned CAMS-style CSV with Location, DateTime and measurement columns."""
    wanted = {"Location", "DateTime", *VARIABLES}
    frame = pd.read_csv(path, usecols=lambda c: c in wanted, low_memory=False)
    for column in VARIABLES:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["Location"] = frame["Location"].astype(str).str.strip().replace(STATION_ALIASES)
    frame["DateTime"] = pd.to_datetime(frame["DateTime"], errors="coerce")
    frame = frame.dropna(subset=["DateTime"])
    return frame.sort_values(["Location", "DateTime"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def builtin_frame() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")
    return read_dataset(DATA_PATH)


def stations_of(frame: pd.DataFrame) -> list[str]:
    return sorted(frame["Location"].dropna().unique().tolist())


def _parse_day(value: str | None, fallback: pd.Timestamp, name: str) -> pd.Timestamp:
    if not value:
        return fallback.normalize()
    try:
        day = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a date like 2024-01-31") from exc
    if pd.isna(day):
        raise ValueError(f"{name} must be a date like 2024-01-31")
    return day.normalize()


def select(frame: pd.DataFrame, station: str = "All", start: str | None = None,
           end: str | None = None) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Filter by station and an inclusive date range. Raises ValueError on bad input."""
    if station != "All" and station not in stations_of(frame):
        raise ValueError(f"Unknown station '{station}'. Choose All or one of: {', '.join(stations_of(frame))}")
    first, last = frame["DateTime"].min(), frame["DateTime"].max()
    start_day = _parse_day(start, first, "start")
    end_day = _parse_day(end, last, "end")
    if start_day > end_day:
        raise ValueError("start must be on or before end")
    selected = frame[(frame["DateTime"] >= start_day) & (frame["DateTime"] < end_day + pd.Timedelta(days=1))]
    if station != "All":
        selected = selected[selected["Location"] == station]
    return selected, start_day, end_day


def _clean(value):
    """Convert numpy/pandas scalars to JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else round(float(value), 2)
    return value


def _series(values) -> list:
    return [_clean(v) for v in values]


def aqi_category(pm25_daily_mean: float) -> str | None:
    if pm25_daily_mean is None or not np.isfinite(pm25_daily_mean):
        return None
    value = math.floor(float(pm25_daily_mean) * 10) / 10  # EPA truncates to 0.1 µg/m³
    for upper, label in AQI_CATEGORIES:
        if value <= upper:
            return label
    return AQI_CATEGORIES[-1][1]


def daily_means(selected: pd.DataFrame, variable: str = "PM2.5") -> pd.DataFrame:
    """Daily mean per station, kept only when at least 18 hours were measured."""
    if selected.empty:
        return pd.DataFrame(columns=["Location", "Day", "mean", "hours"])
    day = selected["DateTime"].dt.floor("D")
    grouped = selected.groupby(["Location", day])[variable].agg(["mean", "count"]).reset_index()
    grouped.columns = ["Location", "Day", "mean", "hours"]
    return grouped[grouped["hours"] >= MIN_HOURS_FOR_DAILY_MEAN].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------

def summary(frame: pd.DataFrame, station: str = "All", start: str | None = None,
            end: str | None = None) -> dict:
    selected, start_day, end_day = select(frame, station, start, end)
    pm = selected["PM2.5"]
    days = daily_means(selected)
    categories = days["mean"].map(aqi_category)
    unhealthy = categories.isin(["Unhealthy", "Very Unhealthy", "Hazardous"])

    latest = selected.dropna(subset=["PM2.5"]).sort_values("DateTime").tail(1)
    latest_record = None
    if not latest.empty:
        row = latest.iloc[0]
        latest_record = {
            "station": row["Location"], "datetime": row["DateTime"].isoformat(),
            "pm25": _clean(row["PM2.5"]), "pm10": _clean(row["PM10"]),
            "temperature": _clean(row["Temperature"]), "humidity": _clean(row["Humidity"]),
        }

    variables = []
    for name in VARIABLES:
        values = selected[name].dropna()
        variables.append({
            "variable": name, "unit": UNITS[name], "observed": int(len(values)),
            "coverage_pct": _clean(100 * len(values) / len(selected)) if len(selected) else 0,
            "mean": _clean(values.mean()) if len(values) else None,
            "median": _clean(values.median()) if len(values) else None,
            "p95": _clean(values.quantile(0.95)) if len(values) else None,
            "max": _clean(values.max()) if len(values) else None,
        })

    station_rows = []
    for name, group in selected.groupby("Location"):
        values = group["PM2.5"].dropna()
        station_rows.append({
            "station": name, "records": int(len(group)), "pm25_observed": int(len(values)),
            "pm25_coverage_pct": _clean(100 * len(values) / len(group)),
            "pm25_mean": _clean(values.mean()) if len(values) else None,
            "first": group["DateTime"].min().isoformat(), "last": group["DateTime"].max().isoformat(),
        })

    return {
        "station": station, "start": start_day.date().isoformat(), "end": end_day.date().isoformat(),
        "records": int(len(selected)), "stations": int(selected["Location"].nunique()),
        "pm25_observed": int(pm.notna().sum()),
        "pm25_mean": _clean(pm.mean()) if pm.notna().any() else None,
        "pm25_median": _clean(pm.median()) if pm.notna().any() else None,
        "pm25_p95": _clean(pm.quantile(0.95)) if pm.notna().any() else None,
        "valid_days": int(len(days)),
        "unhealthy_day_pct": _clean(100 * unhealthy.mean()) if len(days) else None,
        "latest_observation": latest_record,
        "variables": variables,
        "station_rows": station_rows,
        "note": "Historical CAMS-BD measurements, not live monitoring. Day categories use the U.S. EPA PM2.5 "
                "breakpoints on 24-hour means with at least 18 measured hours.",
    }


def history(frame: pd.DataFrame, station: str = "All", start: str | None = None, end: str | None = None,
            frequency: str = "month", variable: str = "PM2.5") -> dict:
    """Resampled mean per station. Stations stay separate so a station joining
    the network (DoE in 2023) does not shift a combined average."""
    if frequency not in FREQUENCIES:
        raise ValueError("frequency must be day, week or month")
    if variable not in VARIABLES:
        raise ValueError(f"variable must be one of: {', '.join(VARIABLES)}")
    selected, _, _ = select(frame, station, start, end)
    rule, label_format = FREQUENCIES[frequency]
    columns = {}
    for name, group in selected.groupby("Location"):
        stats = group.set_index("DateTime")[variable].resample(rule).agg(["mean", "count"])
        if frequency == "month":
            hours = stats.index.days_in_month * 24
        else:
            hours = 24 if frequency == "day" else 168
        enough = stats["count"] >= MIN_PERIOD_COVERAGE[frequency] * hours
        columns[name] = stats["mean"].where(enough)
    if not columns:
        return {"labels": [], "series": [], "frequency": frequency, "variable": variable, "unit": UNITS[variable]}
    table = pd.DataFrame(columns)
    filled = table.notna().any(axis=1)
    if not filled.any():
        return {"labels": [], "series": [], "frequency": frequency, "variable": variable, "unit": UNITS[variable],
                "min_coverage_pct": int(100 * MIN_PERIOD_COVERAGE[frequency])}
    # Trim empty periods at the edges only; gaps inside stay as nulls so the chart breaks the line.
    table = table.loc[filled[filled].index[0]:filled[filled].index[-1]]
    return {
        "labels": [stamp.strftime(label_format) for stamp in table.index],
        "series": [{"name": name, "values": _series(table[name])} for name in table.columns],
        "frequency": frequency, "variable": variable, "unit": UNITS[variable],
        "min_coverage_pct": int(100 * MIN_PERIOD_COVERAGE[frequency]),
    }


def profiles(frame: pd.DataFrame, station: str = "All", start: str | None = None,
             end: str | None = None, variable: str = "PM2.5") -> dict:
    """Seasonal (by month) and daily (by hour) mean profiles per station."""
    if variable not in VARIABLES:
        raise ValueError(f"variable must be one of: {', '.join(VARIABLES)}")
    selected, _, _ = select(frame, station, start, end)
    monthly, hourly = [], []
    for name, group in selected.groupby("Location"):
        by_month = group.groupby(group["DateTime"].dt.month)[variable].mean().reindex(range(1, 13))
        by_hour = group.groupby(group["DateTime"].dt.hour)[variable].mean().reindex(range(24))
        monthly.append({"name": name, "values": _series(by_month)})
        hourly.append({"name": name, "values": _series(by_hour)})
    return {
        "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "hours": [f"{h:02d}:00" for h in range(24)],
        "monthly": monthly, "hourly": hourly, "variable": variable, "unit": UNITS[variable],
    }


def aqi_days(frame: pd.DataFrame, station: str = "All", start: str | None = None,
             end: str | None = None) -> dict:
    """Number of station-days in each PM2.5 category, per year."""
    selected, _, _ = select(frame, station, start, end)
    days = daily_means(selected)
    labels = [label for _, label in AQI_CATEGORIES]
    if days.empty:
        return {"years": [], "categories": labels, "counts": {label: [] for label in labels}}
    days["category"] = days["mean"].map(aqi_category)
    days["year"] = days["Day"].dt.year
    table = pd.crosstab(days["year"], days["category"]).reindex(columns=labels, fill_value=0)
    return {
        "years": [int(y) for y in table.index],
        "categories": labels,
        "counts": {label: [int(v) for v in table[label]] for label in labels},
    }


def coverage(frame: pd.DataFrame) -> dict:
    """Share of hours with a PM2.5 reading, per station and year, within each station's active span."""
    rows = []
    for name, group in frame.groupby("Location"):
        first, last = group["DateTime"].min(), group["DateTime"].max()
        for year in range(first.year, last.year + 1):
            span_start = max(first, pd.Timestamp(year=year, month=1, day=1))
            span_end = min(last, pd.Timestamp(year=year, month=12, day=31, hour=23))
            expected = int((span_end - span_start) / pd.Timedelta(hours=1)) + 1
            in_year = group[group["DateTime"].dt.year == year]
            observed = int(in_year["PM2.5"].notna().sum())
            rows.append({"station": name, "year": year, "expected_hours": expected,
                         "observed_hours": observed,
                         "coverage_pct": _clean(100 * observed / expected) if expected > 0 else 0})
    years = sorted({r["year"] for r in rows})
    series = []
    for name in stations_of(frame):
        lookup = {r["year"]: r["coverage_pct"] for r in rows if r["station"] == name}
        series.append({"name": name, "values": [lookup.get(y) for y in years]})
    return {"years": years, "series": series, "rows": rows}


# ---------------------------------------------------------------------------
# Model results (read from the saved Week 6 and Week 8 outputs)
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing results file: {path.relative_to(REPO)}")
    return pd.read_csv(path)


def model_metrics() -> dict:
    week8 = _read_csv(WEEK8_OUTPUTS / "model_comparison.csv")
    week6_test = _read_csv(WEEK6_OUTPUTS / "test_model_comparison.csv")
    week6_validation = _read_csv(WEEK6_OUTPUTS / "validation_model_comparison.csv")
    return {
        "week8": week8.replace({np.nan: None}).to_dict(orient="records"),
        "week6_test": week6_test.replace({np.nan: None}).to_dict(orient="records"),
        "week6_validation": week6_validation.replace({np.nan: None}).to_dict(orient="records"),
        "note": "Week 6 is a next-hour forecast; Week 8 forecasts 24 and 168 hours. Validation is 2023 and "
                "test is 2024. Errors are PM2.5 concentration errors in µg/m³.",
    }


def lead_errors(horizon: int = 24, split: str = "test") -> dict:
    if horizon not in (24, 168):
        raise ValueError("horizon must be 24 or 168")
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    table = _read_csv(WEEK8_OUTPUTS / f"lead_hour_errors_{horizon}h.csv")
    table = table[table["Split"] == split].sort_values("LeadHour")
    leads = sorted(table["LeadHour"].astype(int).unique().tolist())
    models = {}
    for name, group in table.groupby("Model"):
        group = group.set_index("LeadHour").reindex(leads)
        models[name] = {"mae": _series(group["MAE"]), "rmse": _series(group["RMSE"])}
    crossover = None
    if "Gradient boosting" in models and "Persistence" in models:
        for lead, gb, persistence in zip(leads, models["Gradient boosting"]["mae"], models["Persistence"]["mae"]):
            if gb is not None and persistence is not None and gb < persistence:
                crossover = lead
                break
    return {"horizon": horizon, "split": split, "lead_hours": leads, "models": models,
            "gb_beats_persistence_from_lead": crossover}


def example_forecast(horizon: int = 24) -> dict:
    if horizon not in (24, 168):
        raise ValueError("horizon must be 24 or 168")
    table = _read_csv(WEEK8_OUTPUTS / f"example_forecast_{horizon}h.csv").sort_values(["Model", "LeadHour"])
    first_model = table["Model"].iloc[0]
    reference = table[table["Model"] == first_model]
    return {
        "horizon": horizon, "station": str(table["Station"].iloc[0]), "origin": str(table["Origin"].iloc[0]),
        "timestamps": reference["ForecastTime"].astype(str).tolist(),
        "actual": _series(reference["actual"]),
        "models": {name: _series(group["predicted"]) for name, group in table.groupby("Model")},
    }


def history_csv(frame: pd.DataFrame, **kwargs) -> str:
    data = history(frame, **kwargs)
    table = pd.DataFrame({"period": data["labels"]})
    for series in data["series"]:
        table[f"{series['name']}_{data['variable']}"] = series["values"]
    buffer = io.StringIO()
    table.to_csv(buffer, index=False)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


def _frame() -> pd.DataFrame:
    try:
        return builtin_frame()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _run(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/meta")
def meta_endpoint():
    frame = _frame()
    return {"stations": stations_of(frame), "variables": VARIABLES, "units": UNITS,
            "first_day": frame["DateTime"].min().date().isoformat(),
            "last_day": frame["DateTime"].max().date().isoformat(),
            "frequencies": list(FREQUENCIES), "aqi_categories": [label for _, label in AQI_CATEGORIES]}


@router.get("/summary")
def summary_endpoint(station: str = "All", start: str | None = None, end: str | None = None):
    return _run(summary, _frame(), station, start, end)


@router.get("/history")
def history_endpoint(station: str = "All", start: str | None = None, end: str | None = None,
                     frequency: str = "month", variable: str = "PM2.5"):
    return _run(history, _frame(), station, start, end, frequency, variable)


@router.get("/profiles")
def profiles_endpoint(station: str = "All", start: str | None = None, end: str | None = None,
                      variable: str = "PM2.5"):
    return _run(profiles, _frame(), station, start, end, variable)


@router.get("/aqi-days")
def aqi_days_endpoint(station: str = "All", start: str | None = None, end: str | None = None):
    return _run(aqi_days, _frame(), station, start, end)


@router.get("/coverage")
def coverage_endpoint():
    return _run(coverage, _frame())


@router.get("/model-metrics")
def model_metrics_endpoint():
    return _run(model_metrics)


@router.get("/lead-errors")
def lead_errors_endpoint(horizon: int = Query(24), split: str = "test"):
    return _run(lead_errors, horizon, split)


@router.get("/example-forecast")
def example_forecast_endpoint(horizon: int = Query(24)):
    return _run(example_forecast, horizon)


@router.get("/export/history.csv")
def history_export(station: str = "All", start: str | None = None, end: str | None = None,
                   frequency: str = "month", variable: str = "PM2.5"):
    text = _run(history_csv, _frame(), station=station, start=start, end=end,
                frequency=frequency, variable=variable)
    filename = f"dhaka_{variable.replace('.', '')}_{frequency}_{station}.csv"
    return Response(text, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
