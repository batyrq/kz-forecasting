from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
FORECAST_PATH = BASE_DIR / "outputs" / "predictions" / "forecast.json"
MODEL_REGISTRY_PATH = BASE_DIR / "outputs" / "models" / "model_registry.json"
LEADERBOARD_PATH = BASE_DIR / "outputs" / "metrics" / "leaderboard.csv"


class HistoryPoint(BaseModel):
    timestamp_utc: datetime
    temperature_2m: float | None = None
    wind_speed_10m: float | None = None
    surface_pressure: float | None = None


class ForecastRequest(BaseModel):
    station_id: str = Field(..., description="NOAA station ID")
    recent_history: list[HistoryPoint] | None = Field(
        default=None,
        description="Optional recent observations. The MVP service stores and returns precomputed forecasts.",
    )


class ForecastResponse(BaseModel):
    generated_at: str
    station_id: str
    targets: dict[str, dict[str, Any]]


app = FastAPI(
    title="Kazakhstan Weather Forecast API",
    version="1.0.0",
    description="FastAPI wrapper around the latest meteorological forecasting benchmark artifacts.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _file_mtime_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


@lru_cache(maxsize=1)
def load_forecast_rows() -> list[dict[str, Any]]:
    if not FORECAST_PATH.exists():
        return []
    with FORECAST_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("forecast.json must contain a list of prediction rows")
    return data


@lru_cache(maxsize=1)
def load_model_registry() -> dict[str, Any]:
    if not MODEL_REGISTRY_PATH.exists():
        return {}
    with MODEL_REGISTRY_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("model_registry.json must contain a JSON object")
    return data


def build_station_response(station_id: str) -> ForecastResponse:
    rows = [row for row in load_forecast_rows() if str(row.get("station_id")) == station_id]
    if not rows:
        raise HTTPException(status_code=404, detail=f"No forecast rows found for station_id={station_id}")

    targets: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in rows:
        target = str(row.get("target", "unknown"))
        horizon_label = row.get("horizon_label") or f"{row.get('lead_hours')}h"
        targets[target][str(horizon_label)] = {
            "prediction": row.get("prediction"),
            "model_name": row.get("model_name"),
            "forecast_issue_time_utc": row.get("forecast_issue_time_utc"),
            "forecast_valid_time_utc": row.get("forecast_valid_time_utc"),
        }

    generated_at = _file_mtime_iso(FORECAST_PATH)
    return ForecastResponse(generated_at=generated_at, station_id=station_id, targets=dict(targets))


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Kazakhstan Weather Forecast API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "forecast": "/api/weather/forecast",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if FORECAST_PATH.exists() else "degraded",
        "forecast_artifact": FORECAST_PATH.exists(),
        "model_registry_artifact": MODEL_REGISTRY_PATH.exists(),
        "leaderboard_artifact": LEADERBOARD_PATH.exists(),
        "generated_at": _file_mtime_iso(FORECAST_PATH) if FORECAST_PATH.exists() else None,
        "forecast_rows": len(load_forecast_rows()),
    }


@app.get("/api/weather/models")
def models() -> dict[str, Any]:
    return load_model_registry()


@app.get("/api/weather/forecast/latest", response_model=list[dict[str, Any]])
def latest_forecast() -> list[dict[str, Any]]:
    rows = load_forecast_rows()
    if not rows:
        raise HTTPException(status_code=503, detail="Forecast artifact is missing")
    return rows


@app.get("/api/weather/forecast/{station_id}", response_model=ForecastResponse)
def forecast_by_station(station_id: str) -> ForecastResponse:
    return build_station_response(station_id)


@app.post("/api/weather/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest) -> ForecastResponse:
    return build_station_response(request.station_id)
