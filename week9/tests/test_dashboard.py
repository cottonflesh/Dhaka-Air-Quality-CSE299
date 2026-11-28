"""Week 9 dashboard API checks against the real cleaned dataset."""
import sys
from pathlib import Path

import pytest

WEEK9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEEK9))

from fastapi.testclient import TestClient  # noqa: E402

import app as week9  # noqa: E402
import dashboard  # noqa: E402

client = TestClient(week9.app)


def test_home_is_dashboard_and_week8_page_moved():
    assert "Dhaka Air Quality Dashboard" in client.get("/").text
    assert "Dhaka Air Quality Predictor" in client.get("/predictor").text


def test_week8_api_still_available():
    assert client.get("/api/status").json()["model_loaded"]
    assert client.get("/api/forecast-status").status_code == 200


def test_summary_matches_cleaning_audit():
    summary = client.get("/api/dashboard/summary").json()
    assert summary["records"] == 206271 and summary["pm25_observed"] == 162685


def test_history_is_per_station():
    data = client.get("/api/dashboard/history?frequency=month").json()
    assert [s["name"] for s in data["series"]] == ["BARC", "Darussalam", "DoE"]
    doe = data["series"][2]["values"]
    first_doe = data["labels"][next(i for i, v in enumerate(doe) if v is not None)]
    assert first_doe == "2023-01"  # DoE only reports from 2023


@pytest.mark.parametrize("path", ["/api/dashboard/meta", "/api/dashboard/profiles", "/api/dashboard/aqi-days",
                                  "/api/dashboard/coverage", "/api/dashboard/model-metrics",
                                  "/api/dashboard/lead-errors?horizon=168", "/api/dashboard/example-forecast",
                                  "/api/dashboard/export/history.csv"])
def test_endpoints_respond(path):
    assert client.get(path).status_code == 200


@pytest.mark.parametrize("path", ["/api/dashboard/summary?station=Nowhere", "/api/dashboard/history?frequency=hour",
                                  "/api/dashboard/summary?start=2024-05-01&end=2024-01-01"])
def test_bad_filters_rejected(path):
    assert client.get(path).status_code == 422


@pytest.mark.parametrize("value,label", [(9.0, "Good"), (9.1, "Moderate"), (55.5, "Unhealthy"), (300, "Hazardous")])
def test_aqi_categories(value, label):
    assert dashboard.aqi_category(value) == label


def test_crossover_with_persistence():
    assert dashboard.lead_errors(24)["gb_beats_persistence_from_lead"] == 4
