"""Dataset registry: the built-in CAMS-BD dataset plus user uploads.

An upload goes through validate -> clean -> save. Validation never guesses
silently: every column mapping, dropped row and out-of-range value is listed in
the report the user sees.
"""
from __future__ import annotations

import io
import json
import re
import uuid
import warnings
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .analytics import STATION_ALIASES, read_dataset
from .forecast_core import STATION_NAMES

STANDARD_COLUMNS = [
    "SO2", "NO", "NO2", "NOX", "CO", "O3", "PM2.5", "PM10", "WindSpeed", "WindDirection",
    "Temperature", "Humidity", "Pressure", "SolarRadiation", "Rain",
]
OUTPUT_COLUMNS = ["Location", "DateTime"] + STANDARD_COLUMNS

# Same physical limits as src/clean_dhaka_data.py.
BOUNDS = {
    "SO2": (0, 1000), "NO": (0, 1500), "NO2": (0, 1000), "NOX": (0, 2000), "CO": (0, 100),
    "O3": (0, 1000), "PM2.5": (0, 1500), "PM10": (0, 2000), "WindSpeed": (0, 60),
    "WindDirection": (0, 360), "Temperature": (-20, 60), "Humidity": (0, 100),
    "Pressure": (850, 1100), "SolarRadiation": (0, 1600), "Rain": (0, 300),
}

# Header aliases, compared after lower-casing and removing spaces, dots, dashes,
# underscores, brackets and unit text.
ALIASES = {
    "Location": ["location", "station", "site", "stationname", "monitor"],
    "DateTime": ["datetime", "date&time", "dateandtime", "timestamp", "datetimelocal", "time stamp"],
    "Date": ["date", "day"],
    "Time": ["time", "hour"],
    "PM2.5": ["pm25", "pm2.5", "pm2_5", "pm 2.5", "fine particulate"],
    "PM10": ["pm10", "pm 10"],
    "SO2": ["so2", "so₂"], "NO": ["no"], "NO2": ["no2", "no₂"], "NOX": ["nox"], "CO": ["co"],
    "O3": ["o3", "o₃", "ozone"],
    "WindSpeed": ["windspeed", "ws", "wind speed"],
    "WindDirection": ["winddirection", "winddir", "wd", "wind dir"],
    "Temperature": ["temperature", "temp", "airtemperature"],
    "Humidity": ["humidity", "rh", "relativehumidity"],
    "Pressure": ["pressure", "bp", "barometricpressure"],
    "SolarRadiation": ["solarradiation", "solarrad", "sr"],
    "Rain": ["rain", "rainfall", "precipitation"],
}
MISSING_TOKENS = {"", "na", "nan", "n/a", "none", "null", "-", "--"}


class DatasetError(ValueError):
    """Raised when an uploaded file cannot be used. `report` explains why."""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


def _normalise(header: str) -> str:
    text = str(header).strip().lower()
    text = re.sub(r"\(.*?\)|\[.*?\]", "", text)          # drop units like (µg/m³)
    text = re.sub(r"µg/m³|ug/m3|ppb|ppm|°c|%", "", text)
    return re.sub(r"[\s._\-/]", "", text)


_ALIAS_LOOKUP = {}
for _standard, _names in ALIASES.items():
    for _name in [_standard, *_names]:
        _ALIAS_LOOKUP.setdefault(_normalise(_name), _standard)


def map_columns(columns: list[str]) -> tuple[dict[str, str], list[str]]:
    """Return ({source column: standard name}, unmapped source columns)."""
    mapping, used, unmapped = {}, set(), []
    for column in columns:
        standard = _ALIAS_LOOKUP.get(_normalise(column))
        if standard and standard not in used:
            mapping[column] = standard
            used.add(standard)
        else:
            unmapped.append(str(column))
    return mapping, unmapped


def read_upload(content: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if not content:
        raise DatasetError("The file is empty.")
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise DatasetError(f"The file is larger than {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        if suffix == ".csv":
            return pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False, encoding_errors="replace")
        if suffix in (".xlsx", ".xlsm"):
            return pd.read_excel(io.BytesIO(content), dtype=str, keep_default_na=False, engine="openpyxl")
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"Could not read {filename}: {exc}") from exc
    raise DatasetError("Upload a .csv or .xlsx file.")


def _to_number(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip().str.replace(",", "", regex=False)
    text = text.where(~text.str.lower().isin(MISSING_TOKENS))
    return pd.to_numeric(text, errors="coerce")


def _best_parse(text: pd.Series) -> pd.Series:
    """Parse timestamps, preferring month-first/ISO and switching to day-first
    (common in Bangladesh) only when that reads more rows. The fast inferred-format
    parsers run first; the slow per-row 'mixed' parser is the last resort."""
    def attempt(**kwargs):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # pandas warns while we probe both orders
                return pd.to_datetime(text, errors="coerce", **kwargs)
        except (ValueError, TypeError, OverflowError):
            return pd.Series(pd.NaT, index=text.index)

    default, dayfirst = attempt(), attempt(dayfirst=True)
    best = dayfirst if dayfirst.notna().sum() > default.notna().sum() else default
    if best.notna().mean() < 0.5:
        mixed = attempt(format="mixed", dayfirst=dayfirst.notna().sum() > default.notna().sum())
        if mixed.notna().sum() > best.notna().sum():
            best = mixed
    return best


def _parse_timestamps(raw: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.Series, str]:
    by_standard = {v: k for k, v in mapping.items()}
    if "DateTime" in by_standard:
        text = raw[by_standard["DateTime"]].astype(str).str.strip()
        source = by_standard["DateTime"]
    elif "Date" in by_standard and "Time" in by_standard:
        text = (raw[by_standard["Date"]].astype(str).str.strip() + " " +
                raw[by_standard["Time"]].astype(str).str.strip())
        source = f"{by_standard['Date']} + {by_standard['Time']}"
    elif "Date" in by_standard:
        text = raw[by_standard["Date"]].astype(str).str.strip()
        source = by_standard["Date"]
    else:
        raise DatasetError("No date/time column found. Name it DateTime, Timestamp, or Date and Time.")

    parsed = _best_parse(text)
    # Excel serial numbers (e.g. 45292.5) come through as plain numbers.
    serial = pd.to_numeric(text, errors="coerce")
    is_serial = serial.between(20000, 80000)
    if is_serial.any():
        parsed = parsed.where(~is_serial, pd.Timestamp("1899-12-30") + pd.to_timedelta(serial, unit="D"))
    return parsed, source


def clean_upload(raw: pd.DataFrame, default_station: str = "Uploaded") -> tuple[pd.DataFrame, dict]:
    """Validate and clean an uploaded table. Returns (cleaned frame, report)."""
    raw = raw.dropna(axis=1, how="all")
    raw = raw.loc[:, [str(c).strip() != "" and not str(c).startswith("Unnamed:") for c in raw.columns]]
    mapping, unmapped = map_columns(list(raw.columns))
    report = {
        "rows_in_file": int(len(raw)),
        "columns_in_file": [str(c) for c in raw.columns],
        "column_mapping": {str(k): v for k, v in mapping.items() if v not in ("Date", "Time")},
        "ignored_columns": unmapped,
        "errors": [], "warnings": [],
    }
    if raw.empty:
        raise DatasetError("The file has no data rows.", report)
    if "PM2.5" not in mapping.values():
        report["errors"].append("Required column PM2.5 is missing (accepted names include PM2.5, PM25, PM2_5).")
    try:
        timestamps, time_source = _parse_timestamps(raw, mapping)
        report["timestamp_source"] = time_source
    except DatasetError as exc:
        report["errors"].append(str(exc))
        timestamps = None
    if report["errors"]:
        raise DatasetError(" ".join(report["errors"]), report)

    by_standard = {v: k for k, v in mapping.items()}
    frame = pd.DataFrame(index=raw.index)
    if "Location" in by_standard:
        stations = raw[by_standard["Location"]].astype(str).str.strip().replace(STATION_ALIASES)
        frame["Location"] = stations.where(stations != "", default_station)
    else:
        frame["Location"] = default_station
        report["warnings"].append(f"No station column; every row is assigned to station '{default_station}'.")
    frame["DateTime"] = timestamps.dt.floor("h")

    out_of_range = {}
    for column in STANDARD_COLUMNS:
        if column not in by_standard:
            frame[column] = np.nan
            continue
        values = _to_number(raw[by_standard[column]])
        low, high = BOUNDS[column]
        bad = values.notna() & ~values.between(low, high)
        if bad.any():
            out_of_range[column] = int(bad.sum())
        frame[column] = values.where(~bad)
    report["out_of_range_set_missing"] = out_of_range

    invalid_time = frame["DateTime"].isna()
    report["invalid_timestamps_dropped"] = int(invalid_time.sum())
    frame = frame[~invalid_time]

    # Keep one row per station-hour: the one with the most measurements.
    frame = frame.assign(_filled=frame[STANDARD_COLUMNS].notna().sum(axis=1))
    frame = frame.sort_values(["Location", "DateTime", "_filled"])
    before = len(frame)
    frame = frame.drop_duplicates(["Location", "DateTime"], keep="last").drop(columns="_filled")
    report["duplicates_removed"] = int(before - len(frame))
    frame = frame.sort_values(["Location", "DateTime"]).reset_index(drop=True)

    pm = frame["PM2.5"]
    report.update({
        "rows_kept": int(len(frame)),
        "stations": sorted(frame["Location"].unique().tolist()),
        "first_timestamp": frame["DateTime"].min().isoformat() if len(frame) else None,
        "last_timestamp": frame["DateTime"].max().isoformat() if len(frame) else None,
        "pm25_observed": int(pm.notna().sum()),
        "pm25_coverage_pct": round(100 * float(pm.notna().mean()), 2) if len(frame) else 0.0,
    })
    if not len(frame):
        raise DatasetError("No rows have a valid timestamp.", report)
    if report["pm25_observed"] == 0:
        raise DatasetError("No valid PM2.5 values (all missing or out of range 0–1500).", report)

    unknown = [s for s in report["stations"] if s not in STATION_NAMES]
    if unknown:
        report["warnings"].append(
            "The forecast models were trained on BARC, Darussalam and DoE. For "
            f"{', '.join(unknown)} they use BARC's station code, so treat those forecasts as a transfer test.")
    span_hours = (frame["DateTime"].max() - frame["DateTime"].min()) / pd.Timedelta(hours=1)
    if span_hours < 168 + 24:
        report["warnings"].append("Less than 8 days of data: 24-hour forecasts need 168 past hours plus the target day.")
    if report["invalid_timestamps_dropped"]:
        report["warnings"].append(f"{report['invalid_timestamps_dropped']} rows had an unreadable timestamp and were dropped.")
    if out_of_range:
        report["warnings"].append("Some values were outside physical limits and were set to missing: "
                                  + ", ".join(f"{k} ({v})" for k, v in out_of_range.items()) + ".")
    minutes = timestamps.dropna().dt.minute
    if (minutes != 0).mean() > 0.5:
        report["warnings"].append("Timestamps are not on the hour; readings were grouped into hourly slots.")
    return frame[OUTPUT_COLUMNS], report


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def _upload_dir() -> Path:
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return config.UPLOAD_DIR


def _paths(dataset_id: str) -> tuple[Path, Path]:
    if not _ID_PATTERN.match(dataset_id):
        raise KeyError(dataset_id)
    base = _upload_dir()
    return base / f"{dataset_id}.csv", base / f"{dataset_id}.json"


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40] or "dataset"


def builtin_info() -> dict:
    return {
        "id": config.BUILTIN_DATASET_ID, "name": "CAMS-BD Dhaka 2012–2024 (built-in)", "builtin": True,
        "source": "Mendeley CAMS-BD, cleaned by src/clean_dhaka_data.py",
        "available": config.BUILTIN_DATA_PATH.exists(),
    }


def list_datasets() -> list[dict]:
    items = [builtin_info()]
    for meta_path in sorted(_upload_dir().glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (meta_path.with_suffix(".csv")).exists():
            items.append(meta)
    return items


def get_info(dataset_id: str) -> dict:
    if dataset_id == config.BUILTIN_DATASET_ID:
        return builtin_info()
    csv_path, meta_path = _paths(dataset_id)
    if not csv_path.exists() or not meta_path.exists():
        raise KeyError(dataset_id)
    return json.loads(meta_path.read_text(encoding="utf-8"))


def save_dataset(frame: pd.DataFrame, report: dict, name: str, filename: str) -> dict:
    dataset_id = f"{_slug(name)}-{uuid.uuid4().hex[:6]}"
    csv_path, meta_path = _paths(dataset_id)
    out = frame.copy()
    out["DateTime"] = out["DateTime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(csv_path, index=False)
    meta = {
        "id": dataset_id, "name": name.strip() or Path(filename).stem, "builtin": False,
        "original_filename": filename, "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": report["rows_kept"], "stations": report["stations"],
        "first_timestamp": report["first_timestamp"], "last_timestamp": report["last_timestamp"],
        "report": report,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    load_frame.cache_clear()
    return meta


def delete_dataset(dataset_id: str) -> None:
    if dataset_id == config.BUILTIN_DATASET_ID:
        raise PermissionError("The built-in dataset cannot be deleted.")
    csv_path, meta_path = _paths(dataset_id)
    if not csv_path.exists():
        raise KeyError(dataset_id)
    csv_path.unlink()
    meta_path.unlink(missing_ok=True)
    load_frame.cache_clear()


def dataset_path(dataset_id: str) -> Path:
    if dataset_id == config.BUILTIN_DATASET_ID:
        if not config.BUILTIN_DATA_PATH.exists():
            raise FileNotFoundError(f"Cleaned dataset not found: {config.BUILTIN_DATA_PATH}")
        return config.BUILTIN_DATA_PATH
    csv_path, _ = _paths(dataset_id)
    if not csv_path.exists():
        raise KeyError(dataset_id)
    return csv_path


@lru_cache(maxsize=4)
def load_frame(dataset_id: str) -> pd.DataFrame:
    """Analytics frame (Location, DateTime, main variables) for a dataset id."""
    return read_dataset(dataset_path(dataset_id))
