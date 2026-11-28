# Week 9 — Dashboard and graphs

Proposal plan for Week 9: **Dashboard + graphs**. This week adds a historical analytics dashboard on top of the Week 8 app. Week 8 itself is unchanged.

This replaces the earlier `Week9_Dashboard_Ready_For_Review/` installer, which appended code to `week8/app.py`. Here the dashboard is its own module (`dashboard.py`), and `app.py` adds it to the Week 8 app when the app starts.

## Run

Windows: double-click `run_windows.bat`. macOS/Linux: `./run_mac.sh`. Then open http://127.0.0.1:8000.

| Page | URL |
|---|---|
| Dashboard (new home page) | `/` |
| Week 8 predictor and forecasts | `/predictor` |
| API docs | `/docs` |

Python 3.11 or newer is required, because the saved models need scikit-learn 1.8.

## What the dashboard shows

- **Filters:** station, an inclusive date range and the variable (PM2.5, PM10, NO2, SO2, CO, O3, temperature, humidity, wind speed).
- **Summary cards:**
  - Hourly records.
  - Mean, median and 95th-percentile PM2.5.
  - Share of days that are "Unhealthy" or worse.
  - Latest reading in the chosen range.
- **Trend chart:** daily, weekly or monthly means, with **one line per station**.
  - The old installer averaged all stations together. DoE only starts in 2023, so that combined line jumped when it joined.
  - A period is plotted only when enough of it was measured: 18 of 24 hours for a day, a quarter of the hours for a week or month. Otherwise a month with three readings shows up as a spike (for example, BARC in January 2014).
- **Seasonal and daily profiles:** mean by month and by hour, per station.
- **Days by PM2.5 category, per year:** daily means classified with the U.S. EPA 2024 breakpoints.
  - A day counts only if at least 18 hours were measured (EPA's 75% rule).
  - The category is applied to the 24-hour mean, which is what the breakpoints are defined for, not to single hours.
- **PM2.5 coverage per year:** the share of hours with a PM2.5 reading, measured within each station's active period.
- **Tables:** a summary of each pollutant and weather variable, and a summary of each station.
- **Model comparison:**
  - Week 8 validation and test errors by method.
  - Test MAE by forecast hour. This shows that **persistence beats gradient boosting for the first 3 hours**, and gradient boosting wins from hour 4 onward.
  - An example forecast plotted against the measured values.
  - The Week 6 next-hour results table.
- **Export:** every chart has a PNG button. The trend has a CSV download of exactly what is plotted.

## Files

- `dashboard.py` — the analysis functions (pure pandas, returning JSON) and the `/api/dashboard/*` router.
- `app.py` — loads the Week 8 app, moves its page to `/predictor`, and adds the dashboard.
- `templates/dashboard.html` — the page. It uses Chart.js 4.4.1 and Tailwind from pinned CDN URLs, so the browser needs internet access for the styling and charts.
- `tests/test_dashboard.py` — 20 API tests on the real cleaned dataset.

## Tests

```bash
cd week9 && ../.venv/bin/python -m pytest -q
```

Result: `20 passed`. Among other things, the tests check that the dashboard's totals (206,271 rows, 162,685 PM2.5 readings) match `data/audit/Dataset_Cleaning_Summary.csv`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/dashboard/meta` | Stations, variables, units, date range |
| `GET /api/dashboard/summary?station&start&end` | Summary cards and tables |
| `GET /api/dashboard/history?station&start&end&frequency&variable` | Trend series, one per station |
| `GET /api/dashboard/profiles?…&variable` | Means by month and by hour |
| `GET /api/dashboard/aqi-days?…` | Station-days per PM2.5 category per year |
| `GET /api/dashboard/coverage` | PM2.5 coverage per station per year |
| `GET /api/dashboard/model-metrics` | Week 6 and Week 8 saved results |
| `GET /api/dashboard/lead-errors?horizon&split` | Error by forecast hour |
| `GET /api/dashboard/example-forecast?horizon` | Example forecast vs measured |
| `GET /api/dashboard/export/history.csv?…` | CSV of the trend |
