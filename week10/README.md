# Week 10 — Integration and testing

Proposal plan for Week 10: **Integration + testing**. This week combines everything from Weeks 4–9 into one application. It also adds the **dataset upload module** from the proposal, which was planned for Week 8 but not built then, and an automated test suite.

## Run

Windows: double-click `run_windows.bat`. macOS/Linux: `./run_mac.sh`. Then open **http://127.0.0.1:8000**.

Manual start, from this folder:

```bash
../.venv/bin/python -m uvicorn dhaka_air.main:app --host 127.0.0.1 --port 8000
```

Python 3.11 or newer is required, because the saved models need scikit-learn 1.8. The app uses the cleaned dataset in `data/processed/` and the saved models in `week7/models/` and `week8/models/` as they are; nothing is copied or retrained.

## What is integrated

| Page | From | What it does |
|---|---|---|
| **Dashboard** `/` | Week 9 | Trends, seasonal and daily profiles, PM2.5 category days, coverage, pollutant summary, model comparison and error by forecast hour. **Works on any dataset**, including uploads. |
| **Next-hour & What-if** `/predict` | Weeks 6–7 | Random Forest next-hour forecast with an indicative category. **New:** a what-if sweep that varies one input (current PM2.5, PM10, humidity, wind, …) and plots how the forecast responds, plus a feature-importance chart. |
| **24h / 7-day Forecast** `/forecast` | Week 8 | Gradient boosting, daily repeat and persistence. **New:** loads the 168-hour history straight from a dataset and plots the forecast against what was actually measured, with MAE/RMSE for that forecast. |
| **Datasets** `/datasets` | **New** | Upload CSV/XLSX → validation report → cleaned dataset. Evaluate the saved models on it, download the cleaned CSV, or delete it. |

Each chart can be saved as a PNG. Results can be exported as CSV: trend series, pollutant summary, model comparison, forecasts, what-if sweeps, evaluations and cleaned datasets. The API is documented at `/docs`.

## Dataset upload and validation

The proposal's flow was "Upload CSV/Excel → validate required columns → clean data → save as a new dataset → retrain/test models".

- **Required columns:**
  - A timestamp: `DateTime`, `Timestamp`, `Date & Time`, or separate `Date` + `Time`.
  - `PM2.5`.
- **Optional columns:** station, PM10, gases, weather.
- **Header matching:** case, spacing and units in headers are ignored, so `PM2.5 (µg/m³)`, `pm25`, `Temp (°C)`, `RH (%)` and `Station` are all recognised. Station names such as `BARC (Farmgate)` become `BARC`.
- **Timestamp parsing:**
  - Day-first dates (`13/01/2024`) are detected.
  - Excel serial dates work.
  - Readings that aren't on the hour are grouped into hourly slots.
- **Cleaning** uses the same physical limits as `src/clean_dhaka_data.py`:
  - Values outside those limits become missing.
  - Rows without a readable timestamp are dropped.
  - Duplicate station-hours keep the row with the most measurements.
- **Validation report:** nothing is changed silently. The report lists:
  - Each column mapping.
  - Ignored columns.
  - Dropped and duplicate rows.
  - Out-of-range counts per column.
  - Coverage.
  - Warnings, for example "less than 8 days of data", or "this station was not in the training data, so the model uses BARC's station code".
- **Validate only:** checks a file without saving it.
- **Evaluate:** scores the saved 24h/168h model and both baselines on the uploaded data, using only measured hours, the same windows for every method, and per-station and per-hour errors.
  - Retraining is not offered. A small upload would overwrite a model trained on 10 years of data, and the Week 8 training script (`week8/src/train_evaluate.py`) is the right place for that.

`static/sample_upload.csv` is a demo file: real BARC readings from 1 January to 15 February 2024, in a different column layout with day-first dates. Uploaded files are stored in `week10/data/uploads/`, which git ignores.

## Testing

```bash
cd week10 && ../.venv/bin/python -m pytest -q
```

**Result: 96 passed** (Python 3.12, scikit-learn 1.8.0, pandas 2.3, FastAPI 0.165). Week 9 (20 tests) and Week 8 (5 tests) still pass.

| File | Tests | Covers |
|---|---:|---|
| `test_forecast_core.py` | 12 | Baselines, features, forecast windows never filling future values or crossing splits, unknown-station fallback, batch forecasts matching single forecasts |
| `test_analytics.py` | 19 | EPA category breakpoints at every edge, filters, the 18-hour daily rule, stations kept separate, sparse periods hidden, coverage, saved Week 6/8 results |
| `test_datasets.py` | 14 | Header aliases, day-first dates, Excel serials, duplicates, out-of-range values, missing columns, bad files, `.xlsx`, saving and deleting, path-traversal ids rejected |
| `test_api.py` | 48 | Every page and endpoint, input validation (422s), the Week 8 API still working, exports, and the regression check below |
| `test_integration.py` | 3 | Full user flow, from validate to delete; rejected uploads return a report; a too-short upload cannot be evaluated |

**Regression check.** Week 10 scores the 2024 test year with the generalised window code (batch prediction, configurable splits). It reproduces `week8/outputs/model_comparison.csv` exactly:

| Horizon | Origins | Gradient boosting MAE | RMSE |
|---|---:|---:|---:|
| 24 h | 815 | 26.097 | 44.097 |
| 168 h | 742 | 31.770 | 49.694 |

The dashboard's totals also match the cleaning audit: 206,271 rows and 162,685 PM2.5 readings.

**Manual browser checks** (Chrome engine, desktop width): every page loads with no console errors. Also checked:
- Filters and the frequency and horizon switches update the charts.
- The what-if field switch redraws the curve.
- The forecast page loads measured history and scores the forecast against what was measured.
- The sample upload evaluates.
- "Open" switches the dashboard to the uploaded dataset.

## Findings from integration

- **Persistence beats gradient boosting for the first 3 hours** of the 2024 test (hour 1 MAE: 14.0 vs 19.3). Gradient boosting is better from hour 4. The dashboard shows this crossover. Blending the two by forecast hour would be a cheap improvement.
- **Stuck sensor readings.** A few hours repeat exactly the same value: BARC reads 104.73 for 36 straight hours on 8–9 January 2024. Repeats of 6 hours or more cover 0.4% of BARC, 0.1% of Darussalam and 1.6% of DoE readings. The cleaning step does not flag them yet.
- **Midnight is missing from 2012–2020.** Apart from a single row (Darussalam, 1 November 2012), no BARC or Darussalam reading in that period is at 00:00, so each day has 23 hours. The old workbook's timestamp conversion in `src/clean_dhaka_data.py` drops one hour per day. Fixing it means re-running the cleaning on the raw Mendeley files, which aren't in the repository, and re-running Weeks 5–8. So it is recorded here rather than changed.
- **The 2013–2014 monthly spikes** in BARC come from months with only a handful of readings. The trend chart now hides periods with too few measured hours.

## Code layout

```
week10/
  dhaka_air/
    main.py            FastAPI app: pages and all /api routes
    config.py          paths to data, models, outputs; upload limits
    analytics.py       dashboard analysis (from Week 9)
    datasets.py        upload validation, cleaning, registry
    models.py          next-hour predictor, what-if sweep, 24h/168h forecast, evaluation
    forecast_core.py   Week 8 window/feature code, generalised (configurable splits, batch prediction)
    templates/         dashboard, predict, forecast, datasets pages
    static/            common.js (navigation, charts, export), app.css, sample files
  tests/               pytest suite (96 tests)
  data/uploads/        uploaded datasets (git-ignored)
```
