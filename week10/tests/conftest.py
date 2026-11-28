"""Shared fixtures. Uploads go to a temporary folder, never week10/data/uploads."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

WEEK10 = Path(__file__).resolve().parents[1]
os.environ["DHAKA_AIR_UPLOAD_DIR"] = tempfile.mkdtemp(prefix="dhaka_air_test_uploads_")
sys.path.insert(0, str(WEEK10))

from fastapi.testclient import TestClient  # noqa: E402

from dhaka_air.main import app  # noqa: E402

SAMPLE_CSV = WEEK10 / "dhaka_air" / "static" / "sample_upload.csv"


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture
def sample_csv_bytes():
    return SAMPLE_CSV.read_bytes()
