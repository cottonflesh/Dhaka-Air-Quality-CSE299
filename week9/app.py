"""Week 9 app: the Week 8 predictor and forecasts plus the historical dashboard.

Week 8 stays unchanged. This file loads the Week 8 FastAPI app, moves its page
to /predictor, and adds the dashboard page and API.

Run from this folder:
    python -m uvicorn app:app --port 8000
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
WEEK8 = HERE.parent / "week8"

# Week 8 imports its forecast code as `src.forecast_core`, relative to its own folder.
sys.path.insert(0, str(WEEK8))
_spec = importlib.util.spec_from_file_location("week8_app", WEEK8 / "app.py")
week8_app = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(week8_app)

import dashboard  # noqa: E402  (after the path setup above)

app = week8_app.app
app.title = "Dhaka Air Quality Dashboard"
app.version = "week9"

# The dashboard becomes the home page; the Week 8 page moves to /predictor.
app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/"]


@app.get("/", include_in_schema=False)
def dashboard_page():
    return FileResponse(HERE / "templates" / "dashboard.html")


@app.get("/predictor", include_in_schema=False)
def predictor_page():
    return FileResponse(WEEK8 / "templates" / "index.html")


app.include_router(dashboard.router)
