"""Upload validation and cleaning."""
import io

import numpy as np
import pandas as pd
import pytest

from dhaka_air import datasets
from dhaka_air.datasets import DatasetError, clean_upload, map_columns, read_upload


def table(**columns):
    return pd.DataFrame({k: [str(v) for v in vals] for k, vals in columns.items()})


def test_header_aliases_are_recognised():
    mapping, unmapped = map_columns(["Station", "Date & Time", "PM2.5 (µg/m³)", "pm10", "Temp (°C)",
                                     "RH (%)", "Wind Speed", "Comments"])
    assert mapping == {"Station": "Location", "Date & Time": "DateTime", "PM2.5 (µg/m³)": "PM2.5",
                       "pm10": "PM10", "Temp (°C)": "Temperature", "RH (%)": "Humidity",
                       "Wind Speed": "WindSpeed"}
    assert unmapped == ["Comments"]


def test_day_first_dates_are_detected():
    frame, report = clean_upload(table(Date=["13/01/2024", "14/01/2024"], Time=["05:00", "06:00"], PM25=[40, 41]))
    assert list(frame.DateTime) == [pd.Timestamp("2024-01-13 05:00"), pd.Timestamp("2024-01-14 06:00")]
    assert report["timestamp_source"] == "Date + Time"


def test_excel_serial_timestamps():
    frame, _ = clean_upload(table(DateTime=["45292.25"], **{"PM2.5": [55]}))
    assert frame.DateTime.iloc[0] == pd.Timestamp("2024-01-01 06:00")


def test_duplicates_keep_the_fuller_row_and_bad_values_become_missing():
    raw = table(Location=["BARC", "BARC", "BARC"],
                DateTime=["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 01:00"],
                **{"PM2.5": ["", "70", "2000"], "PM10": ["", "90", "100"]})
    frame, report = clean_upload(raw)
    assert report["duplicates_removed"] == 1
    assert frame.iloc[0]["PM2.5"] == 70 and frame.iloc[0]["PM10"] == 90
    assert np.isnan(frame.iloc[1]["PM2.5"])
    assert report["out_of_range_set_missing"] == {"PM2.5": 1}
    assert any("outside physical limits" in w for w in report["warnings"])


def test_minutes_are_grouped_into_hours():
    frame, report = clean_upload(table(DateTime=["2024-01-01 10:15", "2024-01-01 11:40"], PM25=[40, 50]))
    assert list(frame.DateTime.dt.minute) == [0, 0]
    assert any("not on the hour" in w for w in report["warnings"])


def test_station_aliases_and_default_station():
    frame, _ = clean_upload(table(Site=["DoE (Agargaon)"], DateTime=["2024-01-01"], PM25=[10]))
    assert frame.Location.iloc[0] == "DoE"
    frame, report = clean_upload(table(DateTime=["2024-01-01"], PM25=[10]), default_station="Gulshan")
    assert frame.Location.iloc[0] == "Gulshan"
    assert any("No station column" in w for w in report["warnings"])
    assert any("BARC's station code" in w for w in report["warnings"])


def test_invalid_timestamps_are_dropped_and_reported():
    frame, report = clean_upload(table(DateTime=["2024-01-01 00:00", "garbage"], PM25=[10, 20]))
    assert len(frame) == 1 and report["invalid_timestamps_dropped"] == 1


@pytest.mark.parametrize("raw,message", [
    (table(DateTime=["2024-01-01"], PM10=[10]), "PM2.5 is missing"),
    (table(Reading=["x"], PM25=[10]), "No date/time column"),
    (table(DateTime=["2024-01-01"], PM25=["-5"]), "No valid PM2.5"),
    (table(DateTime=["nonsense"], PM25=[5]), "No rows have a valid timestamp"),
])
def test_unusable_tables_are_rejected_with_reason(raw, message):
    with pytest.raises(DatasetError, match=message) as info:
        clean_upload(raw)
    assert info.value.report  # the user still sees what was found


def test_read_upload_rejects_bad_files():
    with pytest.raises(DatasetError, match="empty"):
        read_upload(b"", "a.csv")
    with pytest.raises(DatasetError, match=".csv or .xlsx"):
        read_upload(b"x", "a.json")
    with pytest.raises(DatasetError):
        read_upload(b"PK\x03\x04 not really excel", "a.xlsx")


def test_read_upload_excel_roundtrip():
    buffer = io.BytesIO()
    pd.DataFrame({"Station": ["BARC"], "Timestamp": ["2024-02-01 03:00"], "PM2.5": [88.5]}).to_excel(buffer, index=False)
    frame, report = clean_upload(read_upload(buffer.getvalue(), "data.xlsx"))
    assert frame.iloc[0]["PM2.5"] == 88.5 and report["rows_kept"] == 1


def test_registry_save_list_delete(sample_csv_bytes):
    frame, report = clean_upload(read_upload(sample_csv_bytes, "sample.csv"))
    meta = datasets.save_dataset(frame, report, "Registry test", "sample.csv")
    assert meta["id"] in [d["id"] for d in datasets.list_datasets()]
    loaded = datasets.load_frame(meta["id"])
    assert len(loaded) == report["rows_kept"]
    datasets.delete_dataset(meta["id"])
    assert meta["id"] not in [d["id"] for d in datasets.list_datasets()]
    with pytest.raises(PermissionError):
        datasets.delete_dataset("cams-bd")
    with pytest.raises(KeyError):
        datasets.get_info("../../etc/passwd")
