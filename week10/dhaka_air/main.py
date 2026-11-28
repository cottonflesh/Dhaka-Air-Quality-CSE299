"""Week 10: integrated Dhaka Air Quality application.

One FastAPI app brings together every earlier milestone:
  Week 6/7  next-hour Random Forest predictor, now with what-if sensitivity
  Week 8    24-hour and 7-day forecasts, now fed from any dataset with measured overlay
  Week 9    historical dashboard and graphs, now for any dataset
  Week 10   dataset upload and validation, model evaluation on uploads, results export

Run from the week10 folder:
    python -m uvicorn dhaka_air.main:app --port 8000
"""
from __future__ import annotations

import io
import json

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import analytics, config, datasets, models
from .forecast_core import HORIZONS

app = FastAPI(title="Dhaka Air Quality Prediction System", version="week10",
              description="CSE299 Section 14, Group 8. PM2.5 analytics, prediction and forecasting for Dhaka.")
app.mount("/static", StaticFiles(directory=config.STATIC), name="static")

PAGES = {"/": "dashboard.html", "/predict": "predict.html", "/forecast": "forecast.html",
         "/datasets": "datasets.html"}


def _page(name: str):
    return lambda: FileResponse(config.TEMPLATES / name)


for _path, _file in PAGES.items():
    app.add_api_route(_path, _page(_file), methods=["GET"], include_in_schema=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _frame(dataset: str) -> pd.DataFrame:
    try:
        return datasets.load_frame(dataset)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset}'") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _run(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except models.ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _timestamp(text: str, field: str = "datetime") -> pd.Timestamp:
    try:
        value = pd.Timestamp(text)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid {field}") from exc
    if pd.isna(value):
        raise HTTPException(status_code=422, detail=f"Invalid {field}")
    if value.tzinfo is not None:
        raise HTTPException(status_code=422, detail=f"Use local Dhaka time without a timezone for {field}")
    return value


def _csv(table: pd.DataFrame, filename: str) -> Response:
    buffer = io.StringIO()
    table.to_csv(buffer, index=False)
    return Response(buffer.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

@app.get("/api/status", tags=["status"])
def status():
    try:
        bundle = models.next_hour_bundle()
        next_hour = {"model_loaded": True, "model": bundle.get("best_model_name", "Random Forest"),
                     "target": bundle.get("target"), "lag_hours": bundle.get("lag_hours"),
                     "split": bundle.get("split"), "selection_basis": bundle.get("selection_basis")}
    except models.ModelUnavailable as exc:
        next_hour = {"model_loaded": False, "error": str(exc)}
    return {**next_hour, **models.forecast_models_status(),
            "builtin_dataset": datasets.builtin_info()["available"], "version": app.version}


# ---------------------------------------------------------------------------
# Datasets (Week 10)
# ---------------------------------------------------------------------------

@app.get("/api/datasets", tags=["datasets"])
def list_datasets():
    return {"datasets": datasets.list_datasets(), "default": config.BUILTIN_DATASET_ID}


@app.post("/api/datasets", tags=["datasets"])
async def upload_dataset(file: UploadFile = File(...), name: str = Form(""),
                         default_station: str = Form("Uploaded"), save: bool = Form(True)):
    """Validate and clean a CSV/XLSX upload. With save=false it only returns the report."""
    content = await file.read(config.MAX_UPLOAD_BYTES + 1)
    station = default_station.strip() or "Uploaded"
    try:
        raw = datasets.read_upload(content, file.filename or "upload.csv")
        frame, report = datasets.clean_upload(raw, station)
    except datasets.DatasetError as exc:
        raise HTTPException(status_code=422, detail={"message": str(exc), "report": exc.report}) from exc
    preview = frame.head(10).assign(DateTime=lambda f: f["DateTime"].dt.strftime("%Y-%m-%d %H:%M"))
    preview_rows = json.loads(preview.to_json(orient="records"))
    if not save:
        return {"saved": False, "report": report, "preview": preview_rows}
    meta = datasets.save_dataset(frame, report, name or (file.filename or "upload"), file.filename or "upload.csv")
    return {"saved": True, "dataset": meta, "report": report, "preview": preview_rows}


@app.get("/api/datasets/{dataset_id}", tags=["datasets"])
def dataset_info(dataset_id: str):
    try:
        return datasets.get_info(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_id}'") from exc


@app.delete("/api/datasets/{dataset_id}", tags=["datasets"])
def delete_dataset(dataset_id: str):
    try:
        datasets.delete_dataset(dataset_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_id}'") from exc
    return {"deleted": dataset_id}


@app.get("/api/datasets/{dataset_id}/download", tags=["datasets"])
def download_dataset(dataset_id: str):
    try:
        path = datasets.dataset_path(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_id}'") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return FileResponse(path, media_type="text/csv", filename=f"{dataset_id}_cleaned.csv")


@app.get("/api/datasets/{dataset_id}/evaluate", tags=["datasets"])
def evaluate_dataset(dataset_id: str, horizon: int = 24, years: str = "",
                     max_origins_per_station: int = Query(config.MAX_EVALUATION_ORIGINS_PER_STATION, ge=0, le=5000)):
    """Score the saved 24h/168h model and the baselines on this dataset's measured data."""
    try:
        year_list = [int(y) for y in years.replace(" ", "").split(",") if y]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="years must be a comma-separated list like 2023,2024") from exc
    if dataset_id == config.BUILTIN_DATASET_ID and not year_list:
        year_list = [2024]  # never score the built-in data on the years the model was trained on
    result = _run(models.evaluate, _frame(dataset_id), horizon, year_list, max_origins_per_station)
    result["dataset"] = dataset_id
    return result


# ---------------------------------------------------------------------------
# Dashboard (Week 9, now for any dataset)
# ---------------------------------------------------------------------------

@app.get("/api/dashboard/meta", tags=["dashboard"])
def dashboard_meta(dataset: str = config.BUILTIN_DATASET_ID):
    frame = _frame(dataset)
    return {"dataset": dataset, "stations": analytics.stations_of(frame), "variables": analytics.VARIABLES,
            "units": analytics.UNITS, "first_day": frame["DateTime"].min().date().isoformat(),
            "last_day": frame["DateTime"].max().date().isoformat(), "frequencies": list(analytics.FREQUENCIES),
            "aqi_categories": [label for _, label in analytics.AQI_CATEGORIES]}


@app.get("/api/dashboard/summary", tags=["dashboard"])
def dashboard_summary(dataset: str = config.BUILTIN_DATASET_ID, station: str = "All",
                      start: str | None = None, end: str | None = None):
    return _run(analytics.summary, _frame(dataset), station, start, end)


@app.get("/api/dashboard/history", tags=["dashboard"])
def dashboard_history(dataset: str = config.BUILTIN_DATASET_ID, station: str = "All", start: str | None = None,
                      end: str | None = None, frequency: str = "month", variable: str = "PM2.5"):
    return _run(analytics.history, _frame(dataset), station, start, end, frequency, variable)


@app.get("/api/dashboard/profiles", tags=["dashboard"])
def dashboard_profiles(dataset: str = config.BUILTIN_DATASET_ID, station: str = "All", start: str | None = None,
                       end: str | None = None, variable: str = "PM2.5"):
    return _run(analytics.profiles, _frame(dataset), station, start, end, variable)


@app.get("/api/dashboard/aqi-days", tags=["dashboard"])
def dashboard_aqi_days(dataset: str = config.BUILTIN_DATASET_ID, station: str = "All",
                       start: str | None = None, end: str | None = None):
    return _run(analytics.aqi_days, _frame(dataset), station, start, end)


@app.get("/api/dashboard/coverage", tags=["dashboard"])
def dashboard_coverage(dataset: str = config.BUILTIN_DATASET_ID):
    return _run(analytics.coverage, _frame(dataset))


@app.get("/api/dashboard/model-metrics", tags=["dashboard"])
def dashboard_model_metrics():
    return _run(analytics.model_metrics)


@app.get("/api/dashboard/lead-errors", tags=["dashboard"])
def dashboard_lead_errors(horizon: int = 24, split: str = "test"):
    return _run(analytics.lead_errors, horizon, split)


@app.get("/api/dashboard/example-forecast", tags=["dashboard"])
def dashboard_example_forecast(horizon: int = 24):
    return _run(analytics.example_forecast, horizon)


# ---------------------------------------------------------------------------
# Next-hour predictor (Week 6/7) with what-if testing
# ---------------------------------------------------------------------------

class PredictionInput(BaseModel):
    location: str = Field(default="BARC")
    datetime: str
    pm25_current: float = Field(ge=0, le=1500)
    pm25_lag_1h: float | None = Field(default=None, ge=0, le=1500)
    pm25_lag_3h: float | None = Field(default=None, ge=0, le=1500)
    pm25_lag_6h: float | None = Field(default=None, ge=0, le=1500)
    pm25_lag_24h: float | None = Field(default=None, ge=0, le=1500)
    pm10: float | None = Field(default=None, ge=0, le=2000)
    temperature: float | None = Field(default=None, ge=-20, le=60)
    humidity: float | None = Field(default=None, ge=0, le=100)
    wind_speed: float | None = Field(default=None, ge=0, le=60)
    wind_direction: float | None = Field(default=None, ge=0, le=360)
    co: float | None = Field(default=None, ge=0)
    no: float | None = Field(default=None, ge=0)
    no2: float | None = Field(default=None, ge=0)
    nox: float | None = Field(default=None, ge=0)
    so2: float | None = Field(default=None, ge=0)
    o3: float | None = Field(default=None, ge=0)
    pressure: float | None = Field(default=None, ge=850, le=1100)
    solar_radiation: float | None = Field(default=None, ge=0)
    rain: float | None = Field(default=None, ge=0)

    def values(self) -> dict:
        return self.model_dump(exclude={"location", "datetime"})


class SensitivityInput(PredictionInput):
    field: str = "pm25_current"
    steps: int = Field(default=25, ge=5, le=60)


@app.post("/api/predict", tags=["predict"])
def predict(payload: PredictionInput):
    return _run(models.predict_next_hour, payload.location, _timestamp(payload.datetime), payload.values())


@app.post("/api/predict/sensitivity", tags=["predict"])
def predict_sensitivity(payload: SensitivityInput):
    values = payload.model_dump(exclude={"location", "datetime", "field", "steps"})
    return _run(models.sensitivity, payload.location, _timestamp(payload.datetime), values,
                payload.field, payload.steps)


@app.get("/api/predict/feature-importance", tags=["predict"])
def predict_feature_importance(top: int = Query(12, ge=1, le=40)):
    return {"features": _run(models.feature_importance, top)}


# ---------------------------------------------------------------------------
# 24-hour and 7-day forecasts (Week 8)
# ---------------------------------------------------------------------------

class ForecastInput(BaseModel):
    history: list[float | None] = Field(min_length=168, max_length=168)
    station: str = Field(default="BARC")
    origin: str
    horizon: int = Field(default=24)
    methods: list[str] = Field(default_factory=lambda: list(models.METHODS))


class SequenceInput(BaseModel):
    """Week 8 request shape, kept so the Week 8 page and scripts still work."""
    history: list[float | None] = Field(min_length=168, max_length=168)
    station: str = Field(default="BARC")
    origin: str
    horizon: int = Field(default=24)
    method: str = Field(default="Gradient boosting")


@app.post("/api/forecast", tags=["forecast"])
def forecast(payload: ForecastInput):
    return _run(models.forecast, payload.history, payload.station.strip(), _timestamp(payload.origin, "origin"),
                payload.horizon, payload.methods)


@app.post("/api/forecast-sequence", tags=["forecast"])
def forecast_sequence(payload: SequenceInput):
    result = _run(models.forecast, payload.history, payload.station.strip(), _timestamp(payload.origin, "origin"),
                  payload.horizon, [payload.method])
    return {"station": result["station"], "origin": result["origin"], "horizon_hours": result["horizon_hours"],
            "method": payload.method, "unit": result["unit"], "forecast_pm25": result["forecasts"][payload.method],
            "timestamps": result["timestamps"], "note": result["note"]}


@app.get("/api/forecast/history", tags=["forecast"])
def forecast_history(station: str, day: str, dataset: str = config.BUILTIN_DATASET_ID, horizon: int = 168):
    """Measured 168 hours ending at `day` 23:00, plus the measured future for comparison."""
    if horizon not in HORIZONS:
        raise HTTPException(status_code=422, detail="horizon must be 24 or 168")
    return _run(models.history_window, _frame(dataset), station, _timestamp(day, "day"), horizon)


@app.get("/api/forecast-status", tags=["forecast"])
def forecast_status():
    loaded = models.forecast_models_status()
    return {"available_methods": ["Persistence", "Daily repeat"] + (["Gradient boosting"] if all(loaded.values()) else []),
            "horizons": list(HORIZONS), "history_hours": 168, **loaded}


@app.get("/api/sample-history", tags=["forecast"])
def sample_history():
    return json.loads((config.STATIC / "sample_history.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Results export
# ---------------------------------------------------------------------------

@app.get("/api/export/history.csv", tags=["export"])
def export_history(dataset: str = config.BUILTIN_DATASET_ID, station: str = "All", start: str | None = None,
                   end: str | None = None, frequency: str = "month", variable: str = "PM2.5"):
    text = _run(analytics.history_csv, _frame(dataset), station=station, start=start, end=end,
                frequency=frequency, variable=variable)
    filename = f"{dataset}_{variable.replace('.', '')}_{frequency}_{station}.csv"
    return Response(text, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/export/model-comparison.csv", tags=["export"])
def export_model_comparison():
    path = config.WEEK8_OUTPUTS / "model_comparison.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="week8/outputs/model_comparison.csv is missing")
    return _csv(pd.read_csv(path), "week8_model_comparison.csv")


@app.get("/api/export/summary.csv", tags=["export"])
def export_summary(dataset: str = config.BUILTIN_DATASET_ID, station: str = "All",
                   start: str | None = None, end: str | None = None):
    data = _run(analytics.summary, _frame(dataset), station, start, end)
    return _csv(pd.DataFrame(data["variables"]), f"{dataset}_summary_{station}.csv")
