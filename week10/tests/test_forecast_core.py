"""Forecast window and feature code (carried over from Week 8, plus Week 10 changes)."""
import numpy as np
import pandas as pd
import pytest

from dhaka_air import models
from dhaka_air.forecast_core import (CONTEXT_HOURS, baseline, build_features, fill_history, forecast_many,
                                     forecast_ml, make_windows, station_code, to_series_frame)

HISTORY = np.arange(1, CONTEXT_HOURS + 1, dtype=float)
ORIGIN = pd.Timestamp("2024-03-01 23:00:00")


def synthetic_frame(days=20, station="BARC", start="2024-01-01"):
    times = pd.date_range(start, periods=days * 24, freq="h")
    values = 80 + 30 * np.sin(2 * np.pi * times.hour / 24)
    return pd.DataFrame({"Location": station, "DateTime": times, "PM2.5": values})


def test_daily_repeat_baseline_tiles_last_day():
    result = baseline(HISTORY, 168, "Daily repeat")
    assert len(result) == 168
    np.testing.assert_equal(result[:24], HISTORY[-24:])
    np.testing.assert_equal(result[144:], HISTORY[-24:])


def test_persistence_repeats_latest_value():
    np.testing.assert_equal(baseline(HISTORY, 24, "Persistence"), np.full(24, 168.0))


def test_unknown_baseline_rejected():
    with pytest.raises(ValueError):
        baseline(HISTORY, 24, "Climatology")


@pytest.mark.parametrize("horizon", [24, 168])
def test_feature_rows_one_per_lead_hour(horizon):
    features = build_features(HISTORY, "BARC", ORIGIN, horizon)
    assert len(features) == horizon
    assert features.lead_hour.iloc[-1] == horizon
    assert np.isfinite(features.to_numpy()).all()
    assert features.recent_pm25.iloc[0] == HISTORY[-1]


def test_short_or_incomplete_history_rejected():
    with pytest.raises(ValueError):
        build_features(HISTORY[:24], "BARC", ORIGIN, 24)
    broken = HISTORY.copy(); broken[5] = np.nan
    with pytest.raises(ValueError):
        build_features(broken, "BARC", ORIGIN, 24)


def test_unknown_station_uses_barc_code():
    assert station_code("DoE") == 2
    assert station_code("Gulshan") == station_code("BARC") == 0


def test_fill_history_uses_only_the_history():
    filled = fill_history([None, 5.0, None, 7.0])
    np.testing.assert_equal(filled, [5.0, 5.0, 5.0, 7.0])


def test_windows_never_fill_future_and_respect_split():
    frame = synthetic_frame(days=12)
    frame.loc[frame.index[-30], "PM2.5"] = np.nan  # a missing future hour
    data = to_series_frame(frame)
    windows, coverage = make_windows(data, 24, split_of=lambda year: "eval")
    assert windows and all(w.origin.hour == 23 for w in windows)
    assert any(np.isnan(w.actual).any() for w in windows), "missing target hours must stay missing"
    assert all(np.isfinite(w.history).all() for w in windows)
    assert coverage.iloc[0]["Station"] == "BARC"
    none, _ = make_windows(data, 24, split_of=lambda year: None)
    assert none == []


def test_windows_skip_targets_that_cross_splits():
    frame = synthetic_frame(days=30, start="2023-12-10")
    data = to_series_frame(frame)
    windows, _ = make_windows(data, 24, split_of=lambda y: "validation" if y == 2023 else "test")
    for w in windows:
        assert w.origin + pd.Timedelta(hours=1) >= pd.Timestamp("2024-01-01") or \
               w.origin + pd.Timedelta(hours=24) < pd.Timestamp("2024-01-01")


@pytest.mark.parametrize("horizon", [24, 168])
def test_batch_forecast_matches_single_forecasts(horizon):
    model = models.forecast_model(horizon)
    data = to_series_frame(synthetic_frame(days=30))
    windows, _ = make_windows(data, horizon, split_of=lambda year: "eval")
    windows = windows[:5]
    batch = forecast_many(model, windows, horizon)
    for w, values in zip(windows, batch):
        np.testing.assert_allclose(values, forecast_ml(model, w.history, w.station, w.origin, horizon))
        assert (values >= 0).all()
