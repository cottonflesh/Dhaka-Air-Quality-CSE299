"""HTTP API: pages, status, prediction, forecasting, dashboard and exports."""
import pytest

PREDICT = dict(location="BARC", datetime="2024-12-30T14:00", pm25_current=118, pm25_lag_1h=112,
               pm25_lag_3h=105, pm25_lag_6h=92, pm25_lag_24h=126, pm10=180, temperature=24.5, humidity=68)


@pytest.fixture(scope="module")
def barc_history(client):
    return client.get("/api/forecast/history", params={"station": "BARC", "day": "2024-01-09"}).json()


@pytest.mark.parametrize("path", ["/", "/predict", "/forecast", "/datasets"])
def test_pages_are_served(client, path):
    response = client.get(path)
    assert response.status_code == 200 and "<!DOCTYPE html>" in response.text


@pytest.mark.parametrize("path", ["/static/common.js", "/static/app.css", "/static/sample_upload.csv"])
def test_static_files(client, path):
    assert client.get(path).status_code == 200


def test_status_reports_all_models(client):
    status = client.get("/api/status").json()
    assert status["model_loaded"] and status["model_24h_loaded"] and status["model_168h_loaded"]
    assert status["builtin_dataset"]


def test_next_hour_prediction(client):
    result = client.post("/api/predict", json=PREDICT).json()
    assert 0 <= result["predicted_pm25_next_hour"] <= 1500
    assert result["category"] in {"Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy",
                                  "Very Unhealthy", "Hazardous"}


@pytest.mark.parametrize("change", [{"pm25_current": -1}, {"humidity": 140}, {"datetime": "not a time"},
                                    {"datetime": "2024-01-01T10:00+06:00"}])
def test_prediction_rejects_bad_input(client, change):
    assert client.post("/api/predict", json={**PREDICT, **change}).status_code == 422


def test_sensitivity_sweep(client):
    result = client.post("/api/predict/sensitivity", json={**PREDICT, "field": "pm25_current", "steps": 10}).json()
    assert len(result["values"]) == len(result["predictions"]) == 10
    assert result["predictions"][-1] > result["predictions"][3]  # far higher PM2.5 now -> higher forecast
    assert client.post("/api/predict/sensitivity", json={**PREDICT, "field": "bogus"}).status_code == 422


def test_feature_importance(client):
    features = client.get("/api/predict/feature-importance?top=5").json()["features"]
    assert len(features) == 5 and features[0]["feature"] == "PM25_Current"


def test_history_window(barc_history):
    assert len(barc_history["history"]) == 168 and len(barc_history["actual"]) == 168
    assert barc_history["origin"] == "2024-01-09T23:00:00"


@pytest.mark.parametrize("horizon", [24, 168])
def test_forecast_all_methods(client, barc_history, horizon):
    result = client.post("/api/forecast", json={"history": barc_history["history"], "station": "BARC",
                                                "origin": "2024-01-09T23:00:00", "horizon": horizon}).json()
    assert set(result["forecasts"]) == {"Gradient boosting", "Daily repeat", "Persistence"}
    assert all(len(v) == horizon for v in result["forecasts"].values())
    assert len(result["timestamps"]) == horizon


def test_week8_forecast_endpoint_still_works(client, barc_history):
    result = client.post("/api/forecast-sequence", json={"history": barc_history["history"], "station": "BARC",
                                                         "origin": "2024-01-09T23:00:00", "horizon": 24,
                                                         "method": "Persistence"}).json()
    assert result["forecast_pm25"] == [barc_history["history"][-1]] * 24


@pytest.mark.parametrize("change,status", [
    ({"origin": "2024-01-09T22:00:00"}, 422),         # must end at 23:00
    ({"horizon": 48}, 422),
    ({"methods": ["Prophet"]}, 422),
    ({"history": [None] * 100 + [50.0] * 68}, 422),   # under 70% measured
    ({"history": [50.0] * 167 + [None]}, 422),         # latest hour missing
    ({"history": [50.0] * 167 + [5000.0]}, 422),
    ({"history": [50.0] * 100}, 422),
])
def test_forecast_rejects_bad_requests(client, barc_history, change, status):
    body = {"history": barc_history["history"], "station": "BARC", "origin": "2024-01-09T23:00:00", "horizon": 24}
    assert client.post("/api/forecast", json={**body, **change}).status_code == status


def test_unknown_station_forecast_has_a_note(client):
    result = client.post("/api/forecast", json={"history": [60.0] * 168, "station": "Gulshan",
                                                "origin": "2024-01-09T23:00:00", "horizon": 24}).json()
    assert "BARC's station code" in result["note"]


@pytest.mark.parametrize("path", [
    "/api/dashboard/meta", "/api/dashboard/summary?station=DoE&start=2024-01-01&end=2024-12-31",
    "/api/dashboard/history?frequency=week&variable=PM10", "/api/dashboard/profiles?variable=Temperature",
    "/api/dashboard/aqi-days?station=BARC", "/api/dashboard/coverage", "/api/dashboard/model-metrics",
    "/api/dashboard/lead-errors?horizon=168&split=validation", "/api/dashboard/example-forecast?horizon=168",
])
def test_dashboard_endpoints(client, path):
    assert client.get(path).status_code == 200


@pytest.mark.parametrize("path,status", [
    ("/api/dashboard/summary?station=Nowhere", 422), ("/api/dashboard/history?frequency=hour", 422),
    ("/api/dashboard/summary?start=2024-05-01&end=2024-01-01", 422), ("/api/dashboard/lead-errors?horizon=12", 422),
    ("/api/dashboard/summary?dataset=missing-abc123", 404), ("/api/dashboard/meta?dataset=../secret", 404),
])
def test_dashboard_errors(client, path, status):
    assert client.get(path).status_code == status


def test_dashboard_numbers_match_cleaning_audit(client):
    summary = client.get("/api/dashboard/summary").json()
    assert summary["records"] == 206271 and summary["pm25_observed"] == 162685  # data/audit/Dataset_Cleaning_Summary.csv


@pytest.mark.parametrize("path,first_line", [
    ("/api/export/history.csv?station=BARC&frequency=month", "period,BARC_PM2.5"),
    ("/api/export/model-comparison.csv", "HorizonHours,Split,Model"),
    ("/api/export/summary.csv?station=DoE", "variable,unit,observed"),
])
def test_exports(client, path, first_line):
    response = client.get(path)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    assert response.text.startswith(first_line)
    assert "attachment" in response.headers["content-disposition"]


@pytest.mark.parametrize("horizon,mae,rmse,origins", [(24, 26.097, 44.097, 815), (168, 31.77, 49.694, 742)])
def test_builtin_evaluation_reproduces_week8_test_results(client, horizon, mae, rmse, origins):
    """Regression check: the integrated app scores 2024 exactly as week8/outputs/model_comparison.csv."""
    result = client.get(f"/api/datasets/cams-bd/evaluate?horizon={horizon}&max_origins_per_station=0").json()
    best = result["overall"][0]
    assert result["years"] == [2024] and result["origins"] == origins
    assert best["Model"] == "Gradient boosting" and best["MAE"] == mae and best["RMSE"] == rmse
