Dhaka Air Quality Prediction System
CSE299 | Section 14 | Group 8
Team
Member	Student ID
Nizam Uddin Nihon	2031139342
Ikramun Masud Lubaba	2232451042
Md Huzayfa	2222948642


About the project
A web application for exploring historical air-quality data in Dhaka and forecasting PM2.5 levels. It uses CAMS-BD measurements from 2012–2024 for BARC (Farmgate), Darussalam (Mirpur), and DoE (Agargaon).
Features
- Dashboard: PM2.5 and other pollutant trends, seasonal patterns, hourly averages, data coverage, and model results.
- Station map: Interactive map of the three monitoring stations. Click a station to filter the dashboard and view its historical PM2.5 summary.
- Next-hour prediction: Random Forest prediction with a what-if graph and feature importance.
- 24-hour and 7-day forecast: Gradient Boosting forecasts compared with Persistence and Daily Repeat.
- Datasets: Upload CSV or Excel files, check and clean measurements, and evaluate the saved forecasting models.
Run the application
Requires Python 3.11 or newer.
1. Download and extract the repository.
2. Open the week10 folder.
3. On Windows, double-click run_windows.bat.
4. Open http://127.0.0.1:8000 in your browser.
For macOS or Linux, run bash run_mac.sh from the week10 folder.

See [README.md](week10/README.md) for more details.
Project files
- data/processed/ — cleaned CAMS-BD dataset
- week6/ and week7/ — next-hour model and web app work
- week8/ — 24-hour and 7-day forecasting models and results
- week9/ — dashboard development
- week10/ — current application
The built-in readings are historical, not live pollution data. PM2.5 forecasts are concentrations in µg/m³, not official AQI readings.
Data source
CAMS-BD dataset: https://data.mendeley.com/datasets/hwmzyh5w4w/1
