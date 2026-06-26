from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = Path(os.getenv("WEATHER_ICE_ARTIFACTS_DIR", BASE_DIR / "artifacts"))
DATA_DIR = Path(os.getenv("WEATHER_ICE_DATA_DIR", BASE_DIR / "data" / "raw"))


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    clean = df.replace({pd.NA: None})
    return json.loads(clean.to_json(orient="records"))


def _maybe_generate_forecast() -> pd.DataFrame:
    forecast_path = ARTIFACTS_DIR / "predictions" / "final_forecast.csv"
    if forecast_path.exists():
        return _load_csv(forecast_path)

    model_meta = ARTIFACTS_DIR / "metrics" / "model_metadata.json"
    raw_obs = DATA_DIR / "observations.csv"
    if not model_meta.exists() or not raw_obs.exists():
        return pd.DataFrame()

    try:
        import weather_ice_colab_pipeline as pipeline

        pipeline.CONFIG.update(
            {
                "task_mode": "weather",
                "run_weather": True,
                "run_ice": False,
                "use_uploaded_files": False,
                "use_direct_urls": False,
                "save_outputs": True,
                "output_root": str(ARTIFACTS_DIR),
                "input_root": str(DATA_DIR),
            }
        )
        pipeline.forecast()
    except Exception:
        return pd.DataFrame()

    return _load_csv(forecast_path)


def _build_nested_forecast(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"generated_at": None, "entities": []}

    generated_at = None
    if "forecast_generated_at_utc" in df.columns:
        generated_at = str(df["forecast_generated_at_utc"].dropna().iloc[0]) if not df["forecast_generated_at_utc"].dropna().empty else None
    entities: List[Dict[str, Any]] = []

    for entity_id, entity_df in df.groupby("entity_id", dropna=False):
        horizons: List[Dict[str, Any]] = []
        for horizon, horizon_df in entity_df.groupby("horizon_hours", dropna=False):
            targets: Dict[str, Any] = {}
            for _, row in horizon_df.iterrows():
                target_name = row.get("target_name") or row.get("target_key") or row.get("target_col")
                targets[str(target_name)] = {
                    "prediction": None if pd.isna(row.get("prediction")) else float(row.get("prediction")),
                    "prediction_type": row.get("prediction_type"),
                    "unit": row.get("unit"),
                    "model_name": row.get("model_name"),
                    "target_mode": row.get("target_mode"),
                }
                if pd.notna(row.get("recommended_threshold")):
                    targets[str(target_name)]["recommended_threshold"] = float(row.get("recommended_threshold"))
                if pd.notna(row.get("risk_class")):
                    targets[str(target_name)]["risk_class"] = row.get("risk_class")
                if pd.notna(row.get("risk_probability")):
                    targets[str(target_name)]["risk_probability"] = float(row.get("risk_probability"))
            horizons.append(
                {
                    "horizon_hours": int(horizon),
                    "targets": targets,
                }
            )

        city_name = None
        if "city_name" in entity_df.columns and entity_df["city_name"].notna().any():
            city_name = str(entity_df["city_name"].dropna().iloc[0])
        entities.append({"entity_id": str(entity_id), "city_name": city_name, "forecasts": sorted(horizons, key=lambda x: x["horizon_hours"])})

    return {"generated_at": generated_at, "entities": sorted(entities, key=lambda x: x["entity_id"]) }


@dataclass
class AppState:
    forecast_df: pd.DataFrame
    leaderboard_df: pd.DataFrame
    holdout_df: pd.DataFrame
    summary_payload: Dict[str, Any]
    forecast_payload: Dict[str, Any]
    report_md: str
    model_metadata: Dict[str, Any]


def load_state() -> AppState:
    forecast_df = _load_csv(ARTIFACTS_DIR / "predictions" / "final_forecast.csv")
    if forecast_df.empty:
        forecast_df = _maybe_generate_forecast()

    summary_payload = _load_json(ARTIFACTS_DIR / "predictions" / "frontend_summary_payload.json")
    if not summary_payload and not forecast_df.empty:
        summary_payload = {
            "project_name": "Weather + Ice Risk MVP",
            "mode_selected": "train_mode",
            "data_summary": {},
            "targets_trained": sorted(set(forecast_df["target_col"].dropna().unique())) if "target_col" in forecast_df.columns else [],
            "horizons": sorted(set(int(x) for x in forecast_df["horizon_hours"].dropna().unique())) if "horizon_hours" in forecast_df.columns else [],
            "best_models": {},
            "holdout_summary": [],
            "notes": ["Generated by FastAPI service from committed artifacts."],
        }

    forecast_payload = _load_json(ARTIFACTS_DIR / "predictions" / "frontend_forecast_payload.json")
    if not forecast_payload:
        forecast_payload = _build_nested_forecast(forecast_df)

    leaderboard_df = _load_csv(ARTIFACTS_DIR / "metrics" / "leaderboard.csv")
    holdout_df = _load_csv(ARTIFACTS_DIR / "metrics" / "holdout_metrics.csv")
    report_md = _load_text(ARTIFACTS_DIR / "report.md")
    model_metadata = _load_json(ARTIFACTS_DIR / "metrics" / "model_metadata.json")
    if not model_metadata:
        model_metadata = _load_json(ARTIFACTS_DIR / "models" / "model_metadata.json")

    return AppState(
        forecast_df=forecast_df,
        leaderboard_df=leaderboard_df,
        holdout_df=holdout_df,
        summary_payload=summary_payload,
        forecast_payload=forecast_payload,
        report_md=report_md,
        model_metadata=model_metadata,
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="Weather + Ice Risk MVP API",
        version="1.0.0",
        description="FastAPI wrapper around the committed weather forecasting MVP artifacts.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _startup() -> None:
        app.state.bundle = load_state()

    def get_bundle() -> AppState:
        bundle = getattr(app.state, "bundle", None)
        if bundle is None:
            bundle = load_state()
            app.state.bundle = bundle
        return bundle

    @app.get("/health")
    def health() -> Dict[str, Any]:
        bundle = get_bundle()
        return {
            "status": "ok",
            "artifacts_dir": str(ARTIFACTS_DIR),
            "data_dir": str(DATA_DIR),
            "forecast_rows": int(len(bundle.forecast_df)),
            "leaderboard_rows": int(len(bundle.leaderboard_df)),
            "holdout_rows": int(len(bundle.holdout_df)),
            "models_loaded": bool(bundle.model_metadata),
        }

    @app.get("/summary")
    def summary() -> Dict[str, Any]:
        return get_bundle().summary_payload

    @app.get("/forecast")
    def forecast(
        entity_id: Optional[str] = Query(default=None),
        horizon_hours: Optional[int] = Query(default=None),
        target_name: Optional[str] = Query(default=None),
        model_name: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        df = get_bundle().forecast_df.copy()
        if df.empty:
            return {"count": 0, "items": []}
        if entity_id is not None and "entity_id" in df.columns:
            df = df[df["entity_id"].astype(str) == str(entity_id)]
        if horizon_hours is not None and "horizon_hours" in df.columns:
            df = df[df["horizon_hours"].astype(float) == float(horizon_hours)]
        if target_name is not None and "target_name" in df.columns:
            df = df[df["target_name"].astype(str) == str(target_name)]
        if model_name is not None and "model_name" in df.columns:
            df = df[df["model_name"].astype(str) == str(model_name)]
        return {"count": int(len(df)), "items": _records(df)}

    @app.post("/predict")
    def predict(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        df = get_bundle().forecast_df.copy()
        if df.empty:
            raise HTTPException(status_code=404, detail="No forecast artifacts loaded.")
        for key in ("entity_id", "horizon_hours", "target_name", "model_name"):
            if key in payload and payload[key] is not None and key in df.columns:
                value = payload[key]
                if key == "horizon_hours":
                    df = df[df[key].astype(float) == float(value)]
                else:
                    df = df[df[key].astype(str) == str(value)]
        return {"count": int(len(df)), "items": _records(df)}

    @app.get("/forecast/{entity_id}")
    def forecast_for_entity(entity_id: str) -> Dict[str, Any]:
        payload = get_bundle().forecast_payload
        for entity in payload.get("entities", []):
            if str(entity.get("entity_id")) == str(entity_id):
                return entity
        raise HTTPException(status_code=404, detail=f"Entity '{entity_id}' not found.")

    @app.get("/leaderboard")
    def leaderboard() -> Dict[str, Any]:
        df = get_bundle().leaderboard_df
        return {"count": int(len(df)), "items": _records(df)}

    @app.get("/holdout")
    def holdout() -> Dict[str, Any]:
        df = get_bundle().holdout_df
        return {"count": int(len(df)), "items": _records(df)}

    @app.get("/metadata")
    def metadata() -> Dict[str, Any]:
        return get_bundle().model_metadata

    @app.get("/report", response_class=PlainTextResponse)
    def report() -> str:
        bundle = get_bundle()
        if not bundle.report_md:
            raise HTTPException(status_code=404, detail="Report artifact not found.")
        return bundle.report_md

    @app.get("/forecast-payload")
    def forecast_payload() -> Dict[str, Any]:
        return get_bundle().forecast_payload

    return app


app = create_app()
