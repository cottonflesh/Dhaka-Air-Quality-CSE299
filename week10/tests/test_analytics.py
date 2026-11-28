"""Dashboard analytics on small hand-made data where the answer is known."""
import numpy as np
import pandas as pd
import pytest

from dhaka_air import analytics


def frame_for(stations=("A", "B"), days=3, start="2024-01-01", value=50.0):
    rows = []
    for station in stations:
        for t in pd.date_range(start, periods=days * 24, freq="h"):
            rows.append({"Location": station, "DateTime": t, "PM2.5": value, "PM10": value * 2})
    frame = pd.DataFrame(rows)
    for column in analytics.VARIABLES:
        if column not in frame:
            frame[column] = np.nan
    return frame


@pytest.mark.parametrize("value,label", [
    (0, "Good"), (9.0, "Good"), (9.05, "Good"), (9.1, "Moderate"), (35.4, "Moderate"),
    (35.5, "Unhealthy for Sensitive Groups"), (55.5, "Unhealthy"), (125.5, "Very Unhealthy"),
    (225.5, "Hazardous"), (900, "Hazardous"),
])
def test_aqi_category_breakpoints(value, label):
    assert analytics.aqi_category(value) == label


def test_aqi_category_missing_value():
    assert analytics.aqi_category(float("nan")) is None


def test_select_validates_station_and_dates():
    frame = frame_for()
    with pytest.raises(ValueError, match="Unknown station"):
        analytics.select(frame, "Z")
    with pytest.raises(ValueError, match="start must be on or before end"):
        analytics.select(frame, "All", "2024-01-03", "2024-01-01")
    with pytest.raises(ValueError):
        analytics.select(frame, "All", "not-a-date")
    selected, start, end = analytics.select(frame, "A", "2024-01-02", "2024-01-02")
    assert len(selected) == 24 and set(selected.Location) == {"A"}  # end date is inclusive


def test_daily_mean_needs_18_hours():
    frame = frame_for(stations=("A",), days=2)
    frame = frame.drop(frame.index[24:24 + 7])  # day 2 keeps only 17 hours
    days = analytics.daily_means(frame)
    assert len(days) == 1 and days.iloc[0]["hours"] == 24


def test_history_keeps_stations_separate():
    frame = frame_for()
    frame.loc[frame.Location == "B", "PM2.5"] = 100.0
    data = analytics.history(frame, frequency="day")
    by_name = {s["name"]: s["values"] for s in data["series"]}
    assert by_name["A"] == [50.0] * 3 and by_name["B"] == [100.0] * 3


def test_history_rejects_bad_options():
    with pytest.raises(ValueError):
        analytics.history(frame_for(), frequency="hour")
    with pytest.raises(ValueError):
        analytics.history(frame_for(), variable="Benzene")


def test_summary_counts_unhealthy_days():
    frame = frame_for(stations=("A",), days=4, value=60.0)   # 60 µg/m³ is "Unhealthy"
    frame.loc[frame.DateTime >= "2024-01-03", "PM2.5"] = 20.0  # two Moderate days
    result = analytics.summary(frame)
    assert result["valid_days"] == 4
    assert result["unhealthy_day_pct"] == 50.0
    assert result["latest_observation"]["pm25"] == 20.0


def test_coverage_uses_station_active_span():
    frame = frame_for(stations=("A",), days=2)
    frame.loc[frame.index[:12], "PM2.5"] = np.nan
    result = analytics.coverage(frame)
    assert result["rows"][0]["expected_hours"] == 48
    assert result["rows"][0]["coverage_pct"] == 75.0


def test_saved_model_results_are_readable():
    metrics = analytics.model_metrics()
    assert any(r["Model"] == "Gradient boosting" for r in metrics["week8"])
    lead = analytics.lead_errors(24, "test")
    assert lead["lead_hours"] == list(range(1, 25))
    assert lead["gb_beats_persistence_from_lead"] == 4  # persistence wins hours 1-3 on 2024 data
    example = analytics.example_forecast(24)
    assert len(example["actual"]) == 24 and "Gradient boosting" in example["models"]


def test_sparse_periods_are_hidden():
    frame = frame_for(stations=("A",), days=3)
    frame.loc[frame.DateTime.dt.day == 2, "PM2.5"] = np.nan
    frame.loc[frame.index[24:30], "PM2.5"] = 500.0   # only 6 readings on day 2
    data = analytics.history(frame, frequency="day")
    assert data["series"][0]["values"] == [50.0, None, 50.0]
    assert data["min_coverage_pct"] == 75
