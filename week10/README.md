Dhaka Air Quality — Web Application
This folder contains the current CSE299 web application.
Run
Python 3.11 or newer is required.

Windows: Double-click run_windows.bat.

macOS/Linux: Run bash run_mac.sh in this folder.

Then open http://127.0.0.1:8000. Keep the terminal window open while using the app.
Pages
Page	What it does
Dashboard /	Historical pollution graphs, station filters, seasonal patterns, data coverage, and model results
Station map (Dashboard)	Shows BARC, Darussalam, and DoE; click a marker to filter the dashboard
Next-hour /predict	Random Forest prediction, what-if analysis, and feature importance
Forecast /forecast	24-hour and 7-day PM2.5 forecasts with Gradient Boosting, Persistence, and Daily Repeat
Datasets /datasets	Upload CSV/Excel, validate data, save cleaned files, and evaluate the forecasting models


Using the app
1. Use the Dashboard to select a station and time range. The map and charts show historical measurements.
2. On Next-hour, click Load example, then Predict next-hour PM2.5. Change a field to try the what-if graph.
3. On Forecast, choose a station, date, and forecast length. Click Load measured history, then Forecast.
4. On Datasets, download the sample CSV, select it in the upload form, then use Validate only or Validate & Save.
The map uses Leaflet and OpenStreetMap tiles, so the map background needs an internet connection. The station summaries come from the local dataset.

Uploaded files are saved locally under week10/data/uploads/. Uploading data does not retrain the models.

The project uses historical CAMS-BD data, not live monitoring. Forecast values are PM2.5 concentrations, not official AQI.
Tests
From the week10 folder, with the project's Python environment installed:
../.venv/bin/python -m pytest -q
On Windows, use ..\.venv\Scripts\python.exe -m pytest -q instead.
