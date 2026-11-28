"""Paths and limits shared by the Week 10 application."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
WEEK10 = PACKAGE.parent
REPO = WEEK10.parent

BUILTIN_DATASET_ID = "cams-bd"
BUILTIN_DATA_PATH = REPO / "data" / "processed" / "Dhaka_CAMS_Cleaned_2012_2024.csv"

# Saved models from earlier weeks are used as they are, not copied.
NEXT_HOUR_MODEL_PATH = REPO / "week7" / "models" / "Week6_Best_NextHour_PM25_Model.joblib"
FORECAST_MODEL_DIR = REPO / "week8" / "models"
WEEK6_OUTPUTS = REPO / "week6" / "outputs"
WEEK8_OUTPUTS = REPO / "week8" / "outputs"

TEMPLATES = PACKAGE / "templates"
STATIC = PACKAGE / "static"

# Uploaded datasets live outside git. Tests point this at a temporary folder.
UPLOAD_DIR = Path(os.environ.get("DHAKA_AIR_UPLOAD_DIR", WEEK10 / "data" / "uploads"))

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_EVALUATION_ORIGINS_PER_STATION = 400
