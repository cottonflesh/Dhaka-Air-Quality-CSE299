"""End to end: a user uploads a new dataset and uses it across the whole app."""
import io

import pandas as pd


def test_upload_flow_end_to_end(client, sample_csv_bytes):
    # 1. Validate only: report returned, nothing saved.
    before = {d["id"] for d in client.get("/api/datasets").json()["datasets"]}
    check = client.post("/api/datasets", files={"file": ("barc.csv", sample_csv_bytes, "text/csv")},
                        data={"save": "false"})
    assert check.status_code == 200 and check.json()["saved"] is False
    assert check.json()["report"]["column_mapping"]["Station"] == "Location"
    assert {d["id"] for d in client.get("/api/datasets").json()["datasets"]} == before

    # 2. Save it.
    saved = client.post("/api/datasets", files={"file": ("barc.csv", sample_csv_bytes, "text/csv")},
                        data={"name": "BARC Jan 2024", "save": "true"}).json()
    dataset_id = saved["dataset"]["id"]
    assert saved["report"]["rows_kept"] == 1104 and saved["report"]["stations"] == ["BARC"]
    assert dataset_id in {d["id"] for d in client.get("/api/datasets").json()["datasets"]}

    # 3. The dashboard reads it.
    summary = client.get(f"/api/dashboard/summary?dataset={dataset_id}").json()
    assert summary["records"] == 1104 and summary["start"] == "2024-01-01" and summary["end"] == "2024-02-15"

    # 4. Forecast from its history and compare with the built-in data for the same hours.
    window = client.get(f"/api/forecast/history?dataset={dataset_id}&station=BARC&day=2024-01-20").json()
    builtin = client.get("/api/forecast/history?station=BARC&day=2024-01-20").json()
    assert window["history"] == builtin["history"]
    forecast = client.post("/api/forecast", json={"history": window["history"], "station": "BARC",
                                                  "origin": window["origin"], "horizon": 24}).json()
    assert len(forecast["forecasts"]["Gradient boosting"]) == 24

    # 5. Evaluate the saved models on it.
    evaluation = client.get(f"/api/datasets/{dataset_id}/evaluate?horizon=24").json()
    assert evaluation["origins"] > 30 and evaluation["years"] == "all"
    assert {r["Model"] for r in evaluation["overall"]} == {"Gradient boosting", "Persistence", "Daily repeat"}

    # 6. Export and download.
    exported = client.get(f"/api/export/history.csv?dataset={dataset_id}&frequency=day")
    assert exported.text.splitlines()[0] == "period,BARC_PM2.5" and len(exported.text.splitlines()) == 47
    cleaned = pd.read_csv(io.StringIO(client.get(f"/api/datasets/{dataset_id}/download").text))
    assert len(cleaned) == 1104 and "PM2.5" in cleaned.columns

    # 7. Delete it.
    assert client.delete(f"/api/datasets/{dataset_id}").status_code == 200
    assert client.get(f"/api/dashboard/summary?dataset={dataset_id}").status_code == 404


def test_invalid_upload_returns_report(client):
    bad = b"when,reading\n2024-01-01,5\n"
    response = client.post("/api/datasets", files={"file": ("bad.csv", bad, "text/csv")})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "PM2.5" in detail["message"] and detail["report"]["rows_in_file"] == 1


def test_short_upload_cannot_be_evaluated(client):
    csv = "DateTime,PM2.5\n" + "".join(f"2024-03-01 {h:02d}:00,{40 + h}\n" for h in range(24))
    saved = client.post("/api/datasets", files={"file": ("day.csv", csv.encode(), "text/csv")},
                        data={"name": "One day"}).json()
    assert any("Less than 8 days" in w for w in saved["report"]["warnings"])
    response = client.get(f"/api/datasets/{saved['dataset']['id']}/evaluate?horizon=24")
    assert response.status_code == 422 and "No forecast windows" in response.json()["detail"]
    client.delete(f"/api/datasets/{saved['dataset']['id']}")
