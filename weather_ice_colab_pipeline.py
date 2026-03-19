"""
Weather + Ice Risk Colab Pipeline
Single-file Colab/local benchmark pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# =========================
# CONFIG
# =========================

CONFIG: Dict[str, Any] = {
    "task_mode": "both",
    "city_name": "Almaty",
    "timezone": "UTC",
    "datetime_col": "datetime",
    "freq": "1H",
    "weather_horizons": [6, 12, 24, 48],
    "ice_horizons": [1, 3, 6],
    "n_folds": 4,
    "train_min_size": 24 * 90,
    "valid_size": 24 * 14,
    "step_size": 24 * 14,
    "gap_size": 0,
    "final_holdout_size": 24 * 14,
    "precip_threshold": 0.1,
    "use_uploaded_files": True,
    "use_direct_urls": False,
    "run_install": True,
    "run_weather": True,
    "run_ice": True,
    "save_outputs": True,
    "output_root": "/content/output",
    "input_root": "/content/input",
    "input_sources": {
        "observations": {"path": None, "url": None},
        "forecast": {"path": None, "url": None},
        "era5": {"path": None, "url": None},
        "ice_labels": {"path": None, "url": None},
    },
    "api_fallback": {
        "enabled": False,
        "latitude": 43.2389,
        "longitude": 76.8897,
        "start_date": None,
        "end_date": None,
    },
    "model_sets": {
        "regression": ["last_value_naive", "seasonal_naive_24h", "ridge", "lightgbm", "xgboost", "catboost"],
        "classification": ["logistic_regression", "lightgbm", "xgboost", "catboost"],
        "zero_shot_regression": ["last_value_naive", "seasonal_naive_24h", "ridge"],
        "zero_shot_classification": ["logistic_regression"],
    },
    "winner_metric": {"regression": "rmse", "classification": "pr_auc"},
    "chronos2": {"enabled": False, "note": "Optional stub/skip only."},
}


def log(msg: str) -> None:
    print(f"[weather_ice] {msg}")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def detect_colab() -> bool:
    try:
        import google.colab  # type: ignore

        return True
    except Exception:
        return False


IN_COLAB = detect_colab()


# =========================
# INSTALL
# =========================


def install_requirements() -> None:
    required = [
        "pandas",
        "numpy",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "xgboost",
        "lightgbm",
        "catboost",
        "pyarrow",
        "openpyxl",
        "requests",
        "tqdm",
        "joblib",
    ]
    optional = ["shap", "xarray", "geopandas", "torch"]

    def _check(pkg: str) -> bool:
        mod = {"scikit-learn": "sklearn"}.get(pkg, pkg)
        try:
            __import__(mod)
            return True
        except Exception:
            return False

    missing_required = [p for p in required if not _check(p)]
    if missing_required:
        log(f"Installing required packages: {missing_required}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", *missing_required])

    for pkg in optional:
        if _check(pkg):
            continue
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", pkg])
            log(f"Installed optional package: {pkg}")
        except Exception as exc:
            log(f"WARNING: optional package {pkg} could not be installed: {exc}")


# =========================
# INPUT LOADING
# =========================


def upload_files_if_needed() -> List[Path]:
    saved: List[Path] = []
    if not (IN_COLAB and CONFIG.get("use_uploaded_files", False)):
        return saved
    input_root = ensure_dir(CONFIG["input_root"])
    existing = [p for p in input_root.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet", ".tsv", ".zip"}]
    if existing:
        return saved
    try:
        from google.colab import files  # type: ignore
    except Exception as exc:
        log(f"WARNING: Colab upload unavailable: {exc}")
        return saved
    log("Upload CSV/XLSX/ZIP files now.")
    uploaded = files.upload()
    for name, data in uploaded.items():
        dst = input_root / name
        with open(dst, "wb") as f:
            f.write(data)
        saved.append(dst)
        log(f"Saved upload: {dst}")
    return saved


def download_file(url: str, dst: str | Path, timeout: int = 120) -> Path:
    import requests

    dst = Path(dst)
    ensure_dir(dst.parent)
    log(f"Downloading {url}")
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    dst.write_bytes(r.content)
    if dst.suffix.lower() == ".zip":
        extract_dir = ensure_dir(dst.with_suffix(""))
        with zipfile.ZipFile(dst, "r") as zf:
            zf.extractall(extract_dir)
        return extract_dir
    return dst


def read_any_table(path: str | Path):
    path = Path(path)
    if path.is_dir():
        for candidate in sorted(path.rglob("*")):
            if candidate.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet", ".tsv"}:
                return read_any_table(candidate)
        raise FileNotFoundError(f"No supported table found in {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t")
    if path.suffix.lower() == ".zip":
        tmp = path.with_suffix("")
        ensure_dir(tmp)
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(tmp)
        return read_any_table(tmp)
    raise ValueError(f"Unsupported file type: {path}")


SYNONYMS = {
    "datetime": ["datetime", "timestamp", "time", "date", "valid_time"],
    "entity_id": ["entity_id", "city", "station", "station_id", "district", "segment", "location"],
    "temperature": ["temperature", "temp", "t2m", "temperature_c", "temp_c", "air_temperature"],
    "dew_point": ["dew_point", "dewpoint", "dew_point_c", "dew_point_temperature"],
    "humidity": ["humidity", "rh", "relative_humidity"],
    "pressure": ["pressure", "press", "pressure_hpa", "mslp", "surface_pressure"],
    "wind_speed": ["wind_speed", "wind", "ws", "wind_speed_ms", "wind_speed_mps"],
    "wind_dir": ["wind_dir", "wind_direction", "wd"],
    "wind_gust": ["wind_gust", "gust", "wind_gust_mps"],
    "precipitation": ["precipitation", "precip", "precipitation_mm", "tp", "rain", "rain_mm"],
    "forecast_issue_time": ["forecast_issue_time", "issue_time", "init_time", "forecast_issue"],
    "target_time": ["target_time", "valid_time", "lead_time_target_time"],
    "label": ["label", "event", "ice_label", "slippery_label", "icing_event"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "longitude", "lng"],
}


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower().strip(): c for c in df.columns}
    rename_map = {}
    for canonical, aliases in SYNONYMS.items():
        for alias in aliases:
            if alias.lower() in lower:
                rename_map[lower[alias.lower()]] = canonical
                break
    return df.rename(columns=rename_map)


def _parse_datetime(series, timezone: str):
    s = pd.to_datetime(series, errors="coerce")
    if getattr(s.dt, "tz", None) is None:
        try:
            s = s.dt.tz_localize(timezone)
        except Exception:
            s = s.dt.tz_localize("UTC")
    return s.dt.tz_convert("UTC")


def standardize_columns(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    df = _normalize_cols(df.copy())
    if "entity_id" not in df.columns:
        df["entity_id"] = CONFIG["city_name"]
    if "datetime" in df.columns:
        df["datetime"] = _parse_datetime(df["datetime"], CONFIG["timezone"])
    if kind == "observations":
        for raw, target in {"temp": "temperature", "t2m": "temperature", "temperature_c": "temperature", "tp": "precipitation"}.items():
            if raw in df.columns and target not in df.columns:
                df[target] = df[raw]
    elif kind == "forecast":
        if "forecast_issue_time" in df.columns:
            df["forecast_issue_time"] = _parse_datetime(df["forecast_issue_time"], CONFIG["timezone"])
        if "target_time" in df.columns:
            df["datetime"] = _parse_datetime(df["target_time"], CONFIG["timezone"])
        for src, dst in {
            "temperature": "temperature_forecast",
            "wind_speed": "wind_speed_forecast",
            "precipitation": "precipitation_forecast",
            "humidity": "humidity_forecast",
            "pressure": "pressure_forecast",
        }.items():
            if src in df.columns and dst not in df.columns:
                df[dst] = df[src]
    elif kind == "era5":
        for src, dst in {
            "temperature": "temperature_reanalysis",
            "dew_point": "dew_point_reanalysis",
            "pressure": "pressure_reanalysis",
            "wind_speed": "wind_speed_reanalysis",
            "precipitation": "precipitation_reanalysis",
        }.items():
            if src in df.columns and dst not in df.columns:
                df[dst] = df[src]
    elif kind == "ice_labels":
        if "label" not in df.columns and "event" in df.columns:
            df["label"] = df["event"]
    return df


def _convert_numeric(df: pd.DataFrame, exclude: Optional[Iterable[str]] = None) -> pd.DataFrame:
    exclude = set(exclude or [])
    for c in df.columns:
        if c in exclude:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]) or pd.api.types.is_numeric_dtype(df[c]):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def preprocess_observations(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(df, "observations")
    if "datetime" not in df.columns:
        raise ValueError("Observations need a datetime column.")
    df["datetime"] = _parse_datetime(df["datetime"], CONFIG["timezone"])
    df["entity_id"] = df["entity_id"].fillna(CONFIG["city_name"]).astype(str)
    df = _convert_numeric(df, exclude=["datetime", "entity_id"])
    return df.sort_values(["entity_id", "datetime"]).drop_duplicates(["entity_id", "datetime"]).reset_index(drop=True)


def preprocess_forecast(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(df, "forecast")
    if "datetime" not in df.columns:
        if "target_time" in df.columns:
            df["datetime"] = _parse_datetime(df["target_time"], CONFIG["timezone"])
        else:
            raise ValueError("Forecast file needs target_time or datetime.")
    df["datetime"] = _parse_datetime(df["datetime"], CONFIG["timezone"])
    if "forecast_issue_time" not in df.columns:
        df["forecast_issue_time"] = pd.NaT
    else:
        df["forecast_issue_time"] = _parse_datetime(df["forecast_issue_time"], CONFIG["timezone"])
    if "lead_time_hours" not in df.columns:
        df["lead_time_hours"] = (df["datetime"] - df["forecast_issue_time"]).dt.total_seconds() / 3600.0
    df = _convert_numeric(df, exclude=["datetime", "forecast_issue_time", "entity_id"])
    return df.sort_values(["entity_id", "datetime", "forecast_issue_time"]).drop_duplicates(["entity_id", "datetime", "forecast_issue_time"]).reset_index(drop=True)


def preprocess_era5(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(df, "era5")
    if "datetime" not in df.columns:
        raise ValueError("ERA5 file needs datetime.")
    df["datetime"] = _parse_datetime(df["datetime"], CONFIG["timezone"])
    df = _convert_numeric(df, exclude=["datetime", "entity_id"])
    return df.sort_values(["entity_id", "datetime"]).drop_duplicates(["entity_id", "datetime"]).reset_index(drop=True)


def preprocess_ice_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(df, "ice_labels")
    if "datetime" not in df.columns:
        raise ValueError("Ice label file needs datetime.")
    if "label" not in df.columns:
        raise ValueError("Ice label file needs label/event column.")
    df["datetime"] = _parse_datetime(df["datetime"], CONFIG["timezone"])
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df = _convert_numeric(df, exclude=["datetime", "entity_id", "label"])
    return df.sort_values(["entity_id", "datetime"]).drop_duplicates(["entity_id", "datetime"]).reset_index(drop=True)


def _file_kind_from_name(name: str) -> Optional[str]:
    n = name.lower()
    if any(k in n for k in ["obs", "observ", "weather"]):
        return "observations"
    if "forecast" in n or "gfs" in n:
        return "forecast"
    if "era5" in n or "reanalysis" in n:
        return "era5"
    if any(k in n for k in ["ice", "label", "slippery", "icing"]):
        return "ice_labels"
    return None


def _try_api_fallback() -> Dict[str, Any]:
    import requests

    api = CONFIG.get("api_fallback", {})
    if not api.get("enabled", False):
        return {}
    lat = api.get("latitude")
    lon = api.get("longitude")
    start_date = api.get("start_date")
    end_date = api.get("end_date")
    if not (lat and lon and start_date and end_date):
        log("API fallback configured but missing latitude/longitude/date range.")
        return {}
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,dew_point_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,wind_direction_10m,wind_gusts_10m,precipitation",
        "timezone": "UTC",
    }
    try:
        r = requests.get(url, params=params, timeout=90)
        r.raise_for_status()
        payload = r.json()
        hourly = payload.get("hourly", {})
        if not hourly:
            return {}
        df = pd.DataFrame(hourly)
        df["datetime"] = pd.to_datetime(df["time"], utc=True)
        df["entity_id"] = CONFIG["city_name"]
        df = df.rename(
            columns={
                "temperature_2m": "temperature",
                "dew_point_2m": "dew_point",
                "relative_humidity_2m": "humidity",
                "surface_pressure": "pressure",
                "wind_speed_10m": "wind_speed",
                "wind_direction_10m": "wind_dir",
                "wind_gusts_10m": "wind_gust",
                "precipitation": "precipitation",
            }
        )
        return {"observations": preprocess_observations(df)}
    except Exception as exc:
        log(f"WARNING: API fallback failed: {exc}")
        return {}


def load_input_data(require_observations: bool = True) -> Dict[str, Any]:
    input_root = ensure_dir(CONFIG["input_root"])
    data: Dict[str, Any] = {"observations": None, "forecast": None, "era5": None, "ice_labels": None, "files_loaded": []}
    loaded_paths: List[Path] = []
    if CONFIG.get("use_uploaded_files", False):
        loaded_paths.extend(upload_files_if_needed())
    for kind, spec in CONFIG.get("input_sources", {}).items():
        path = spec.get("path")
        url = spec.get("url")
        if path and Path(path).exists():
            loaded_paths.append(Path(path))
        elif CONFIG.get("use_direct_urls", False) and url:
            downloaded = download_file(url, input_root / Path(url).name)
            if downloaded.is_dir():
                loaded_paths.extend(list(downloaded.rglob("*")))
            else:
                loaded_paths.append(downloaded)
    for p in sorted(input_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet", ".tsv", ".zip"} and p not in loaded_paths:
            loaded_paths.append(p)

    by_kind: Dict[str, List[Path]] = {"observations": [], "forecast": [], "era5": [], "ice_labels": []}
    for p in loaded_paths:
        kind = _file_kind_from_name(p.name)
        if kind:
            by_kind[kind].append(p)

    def _read_all(paths: List[Path]) -> List[pd.DataFrame]:
        frames = []
        for p in paths:
            try:
                frames.append(read_any_table(p))
            except Exception as exc:
                log(f"WARNING: could not read {p}: {exc}")
        return frames

    if by_kind["observations"]:
        data["observations"] = preprocess_observations(pd.concat(_read_all(by_kind["observations"]), ignore_index=True, sort=False))
    if by_kind["forecast"]:
        data["forecast"] = preprocess_forecast(pd.concat(_read_all(by_kind["forecast"]), ignore_index=True, sort=False))
    if by_kind["era5"]:
        data["era5"] = preprocess_era5(pd.concat(_read_all(by_kind["era5"]), ignore_index=True, sort=False))
    if by_kind["ice_labels"]:
        data["ice_labels"] = preprocess_ice_labels(pd.concat(_read_all(by_kind["ice_labels"]), ignore_index=True, sort=False))
    if data["observations"] is None:
        api_data = _try_api_fallback()
        if api_data.get("observations") is not None:
            data["observations"] = api_data["observations"]
    if data["observations"] is None and require_observations:
        raise FileNotFoundError("No observations found. Upload observations.csv/xlsx or configure a URL/API fallback.")
    if data["observations"] is None:
        log("WARNING: no observations found yet. setup_data can still proceed, but build/benchmark will require observations.")
    data["files_loaded"] = [str(p) for p in loaded_paths]
    return data


def source_availability_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    summary = {}
    for key in ["observations", "forecast", "era5", "ice_labels"]:
        df = data.get(key)
        summary[key] = {
            "available": bool(df is not None and not df.empty),
            "rows": int(len(df)) if df is not None else 0,
            "date_min": str(pd.to_datetime(df["datetime"]).min()) if df is not None and not df.empty and "datetime" in df.columns else None,
            "date_max": str(pd.to_datetime(df["datetime"]).max()) if df is not None and not df.empty and "datetime" in df.columns else None,
            "entities": int(df["entity_id"].nunique()) if df is not None and not df.empty and "entity_id" in df.columns else 0,
        }
    return summary


def basic_missingness_report(df: Optional[pd.DataFrame], name: str) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame(columns=["table", "column", "missing_count", "missing_pct"])
    return pd.DataFrame(
        {
            "table": name,
            "column": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean() * 100).values,
        }
    ).sort_values("missing_pct", ascending=False)


def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    physics_bounds = {
        "temperature": (-80, 60),
        "dew_point": (-90, 50),
        "humidity": (0, 100),
        "pressure": (850, 1100),
        "wind_speed": (0, 80),
        "wind_gust": (0, 120),
        "wind_dir": (0, 360),
        "precipitation": (0, 500),
    }
    out = df.copy()
    for col, (lo, hi) in physics_bounds.items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").clip(lo, hi)
    return out


def merge_forecast_leakage_safe(df_obs: pd.DataFrame, df_fc: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df_fc is None or df_fc.empty:
        out = df_obs.copy()
        out["selected_forecast_issue_time"] = pd.NaT
        out["forecast_lead_time_hours"] = np.nan
        return out
    fc = df_fc.copy()
    if "target_time" not in fc.columns:
        fc["target_time"] = fc["datetime"]
    if "forecast_issue_time" not in fc.columns:
        fc["forecast_issue_time"] = pd.NaT
    fc["target_time"] = pd.to_datetime(fc["target_time"], utc=True, errors="coerce")
    fc["forecast_issue_time"] = pd.to_datetime(fc["forecast_issue_time"], utc=True, errors="coerce")
    fc = fc.dropna(subset=["entity_id", "target_time"])
    fc_valid = fc.dropna(subset=["forecast_issue_time"]).copy()
    if fc_valid.empty:
        out = df_obs.copy()
        out["selected_forecast_issue_time"] = pd.NaT
        out["forecast_lead_time_hours"] = np.nan
        log("WARNING: forecast file has no usable forecast_issue_time; skipping forecast covariate join to avoid leakage.")
        return out
    fc_valid = fc_valid[fc_valid["forecast_issue_time"] <= fc_valid["target_time"]].copy()
    fc_valid = fc_valid.sort_values(["entity_id", "target_time", "forecast_issue_time"])
    selected = (
        fc_valid.groupby(["entity_id", "target_time"], as_index=False)
        .tail(1)
        .rename(columns={"target_time": "datetime", "forecast_issue_time": "selected_forecast_issue_time"})
    )
    selected["forecast_lead_time_hours"] = (selected["datetime"] - selected["selected_forecast_issue_time"]).dt.total_seconds() / 3600.0
    keep_map = {}
    for base in ["temperature", "wind_speed", "precipitation", "humidity", "pressure", "dew_point", "wind_dir", "wind_gust"]:
        if base in selected.columns:
            keep_map[base] = f"{base}_forecast"
    selected = selected.rename(columns=keep_map)
    keep_cols = ["entity_id", "datetime", "selected_forecast_issue_time", "forecast_lead_time_hours"] + [c for c in selected.columns if c.endswith("_forecast")]
    selected = selected[keep_cols].drop_duplicates(["entity_id", "datetime"])
    return pd.merge(df_obs, selected, on=["entity_id", "datetime"], how="left")


def merge_data(observations: pd.DataFrame, forecast: Optional[pd.DataFrame] = None, era5: Optional[pd.DataFrame] = None, ice_labels: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    base = observations.copy()
    base = merge_forecast_leakage_safe(base, forecast)
    if era5 is not None and not era5.empty:
        base = pd.merge(base, era5, on=["entity_id", "datetime"], how="left")
    if ice_labels is not None and not ice_labels.empty:
        labels = ice_labels.copy().rename(columns={"label": "ice_label"})
        base = pd.merge(base, labels[["entity_id", "datetime", "ice_label"]], on=["entity_id", "datetime"], how="left")
    base = base.sort_values(["entity_id", "datetime"]).drop_duplicates(["entity_id", "datetime"]).reset_index(drop=True)
    return clip_outliers(base)


def preprocess_all(data_dict: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    observations = data_dict["observations"]
    merged = merge_data(observations, data_dict.get("forecast"), data_dict.get("era5"), data_dict.get("ice_labels"))
    missingness = pd.concat(
        [
            basic_missingness_report(observations, "observations"),
            basic_missingness_report(data_dict.get("forecast"), "forecast"),
            basic_missingness_report(data_dict.get("era5"), "era5"),
            basic_missingness_report(data_dict.get("ice_labels"), "ice_labels"),
        ],
        ignore_index=True,
    )
    return merged, missingness


# =========================
# FEATURE ENGINEERING
# =========================


def _ensure_entity(df: pd.DataFrame) -> pd.DataFrame:
    if "entity_id" not in df.columns:
        df["entity_id"] = CONFIG["city_name"]
    df["entity_id"] = df["entity_id"].fillna(CONFIG["city_name"]).astype(str)
    return df


def add_lag_features(df: pd.DataFrame, cols: List[str], lags: List[int]) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby("entity_id", sort=False)
    for c in cols:
        if c not in out.columns:
            continue
        for lag in lags:
            out[f"{c}_lag_{lag}h"] = g[c].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, cols: List[str], windows: List[int]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        shifted = out.groupby("entity_id", sort=False)[c].shift(1)
        for w in windows:
            roll = shifted.groupby(out["entity_id"]).rolling(w, min_periods=1)
            out[f"{c}_roll_mean_{w}h"] = roll.mean().reset_index(level=0, drop=True)
            out[f"{c}_roll_std_{w}h"] = roll.std().reset_index(level=0, drop=True)
            out[f"{c}_roll_min_{w}h"] = roll.min().reset_index(level=0, drop=True)
            out[f"{c}_roll_max_{w}h"] = roll.max().reset_index(level=0, drop=True)
            if c == "precipitation":
                out[f"{c}_roll_sum_{w}h"] = roll.sum().reset_index(level=0, drop=True)
    return out


def _hours_since_true(series: pd.Series) -> pd.Series:
    arr = series.astype(bool).to_numpy()
    idx = np.arange(len(arr))
    last = np.where(arr, idx, np.nan)
    last = pd.Series(last).ffill().to_numpy()
    out = idx - last
    out[np.isnan(last)] = np.nan
    return pd.Series(out, index=series.index)


def add_freeze_thaw_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["temperature", "precipitation", "dew_point", "humidity"]:
        if c not in out.columns:
            out[c] = np.nan
    out["near_zero_temp_flag"] = out["temperature"].between(-2, 2).astype(int)
    out["freeze_flag"] = (out["temperature"] <= 0).astype(int)
    out["thaw_flag"] = (out["temperature"] > 0).astype(int)
    out["freezing_degree_hours"] = np.clip(0 - out["temperature"], 0, None)
    out["thawing_degree_hours"] = np.clip(out["temperature"], 0, None)
    out["zero_crossing_count"] = out.groupby("entity_id", sort=False)["temperature"].transform(
        lambda s: (s.shift(1).fillna(s) * s < 0).astype(int).cumsum()
    )
    out["hours_since_last_freeze"] = out.groupby("entity_id", sort=False)["freeze_flag"].transform(_hours_since_true)
    out["hours_since_last_thaw"] = out.groupby("entity_id", sort=False)["thaw_flag"].transform(_hours_since_true)
    out["refreeze_after_precip_flag"] = (
        (out.groupby("entity_id", sort=False)["precipitation"].shift(1).fillna(0) > CONFIG["precip_threshold"])
        & (out["temperature"] <= 1)
    ).astype(int)
    return out


def add_humidity_dew_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["temperature", "dew_point", "humidity"]:
        if c not in out.columns:
            out[c] = np.nan
    out["dew_point_depression"] = out["temperature"] - out["dew_point"]
    out["humidity_proxy"] = out["humidity"] / 100.0
    out["wetness_proxy"] = 1.0 / (1.0 + np.exp(-(out["humidity"].fillna(0) - 80) / 10.0))
    return out


def add_wind_pressure_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["wind_dir", "pressure"]:
        if c not in out.columns:
            out[c] = np.nan
    out["wind_dir_sin"] = np.sin(np.deg2rad(out["wind_dir"].fillna(0)))
    out["wind_dir_cos"] = np.cos(np.deg2rad(out["wind_dir"].fillna(0)))
    out["pressure_tendency_3h"] = out["pressure"] - out.groupby("entity_id", sort=False)["pressure"].shift(3)
    out["pressure_tendency_6h"] = out["pressure"] - out.groupby("entity_id", sort=False)["pressure"].shift(6)
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["datetime"], utc=True, errors="coerce")
    hour = dt.dt.hour.fillna(0)
    dow = dt.dt.dayofweek.fillna(0)
    month = dt.dt.month.fillna(1)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    out["weekend"] = (dow >= 5).astype(int)
    out["cold_season_flag"] = month.isin([11, 12, 1, 2, 3]).astype(int)
    return out


def add_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["lat", "lon", "elevation"]:
        if c not in out.columns:
            out[c] = np.nan
    return out


def add_forecast_covariate_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "selected_forecast_issue_time" in out.columns:
        out["selected_forecast_issue_time"] = pd.to_datetime(out["selected_forecast_issue_time"], utc=True, errors="coerce")
        out["datetime"] = pd.to_datetime(out["datetime"], utc=True, errors="coerce")
        out["lead_time_hours"] = (out["datetime"] - out["selected_forecast_issue_time"]).dt.total_seconds() / 3600.0
    else:
        out["lead_time_hours"] = np.nan
    for base in ["temperature", "wind_speed", "precipitation", "humidity", "pressure"]:
        fcol = f"{base}_forecast"
        if fcol in out.columns:
            out[f"{base}_forecast_error_proxy"] = out[base] - out[fcol]
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = _ensure_entity(out)
    out["datetime"] = pd.to_datetime(out["datetime"], utc=True, errors="coerce")
    out = out.sort_values(["entity_id", "datetime"]).reset_index(drop=True)
    out = add_lag_features(
        out,
        [
            "temperature",
            "dew_point",
            "humidity",
            "pressure",
            "wind_speed",
            "wind_gust",
            "wind_dir",
            "precipitation",
            "temperature_forecast",
            "wind_speed_forecast",
            "precipitation_forecast",
            "humidity_forecast",
            "pressure_forecast",
            "temperature_reanalysis",
            "dew_point_reanalysis",
            "pressure_reanalysis",
            "wind_speed_reanalysis",
            "precipitation_reanalysis",
        ],
        [1, 2, 3, 6, 12, 24, 48, 72],
    )
    out = add_rolling_features(out, ["temperature", "dew_point", "humidity", "pressure", "wind_speed", "precipitation"], [3, 6, 12, 24, 72])
    out = add_freeze_thaw_features(out)
    out = add_humidity_dew_features(out)
    out = add_wind_pressure_features(out)
    out = add_calendar_features(out)
    out = add_spatial_features(out)
    out = add_forecast_covariate_features(out)
    for c in ["temperature", "dew_point", "humidity", "pressure", "wind_speed", "precipitation"]:
        if c in out.columns:
            out[f"{c}_missing_flag"] = out[c].isna().astype(int)
    return out


# =========================
# TARGET BUILDING
# =========================


def _future_window_sum(grouped: pd.core.groupby.generic.SeriesGroupBy, col: str, horizon: int) -> pd.Series:
    return grouped[col].transform(lambda s: s.shift(-1).rolling(horizon, min_periods=horizon).sum())


def build_weather_targets(df: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby("entity_id", sort=False)
    for h in horizons:
        out[f"temperature_t_plus_{h}h"] = g["temperature"].shift(-h)
        out[f"wind_t_plus_{h}h"] = g["wind_speed"].shift(-h) if "wind_speed" in out.columns else np.nan
        if "precipitation" in out.columns:
            out[f"precip_amount_t_plus_{h}h"] = _future_window_sum(g, "precipitation", h)
            out[f"precip_event_t_plus_{h}h"] = (out[f"precip_amount_t_plus_{h}h"] > CONFIG["precip_threshold"]).astype(int)
        if "humidity" in out.columns:
            out[f"humidity_t_plus_{h}h"] = g["humidity"].shift(-h)
        if "pressure" in out.columns:
            out[f"pressure_t_plus_{h}h"] = g["pressure"].shift(-h)
    return out


def build_ice_targets(df: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby("entity_id", sort=False)
    if "ice_label" in out.columns and out["ice_label"].notna().any():
        out["target_mode"] = "supervised"
        for h in horizons:
            out[f"ice_target_t_plus_{h}h"] = g["ice_label"].shift(-h).fillna(0).astype(int)
        return out
    out["target_mode"] = "weak_label"
    log("WARNING: ice model is trained on weak labels, not true incident labels")
    for h in horizons:
        future_temp = g["temperature"].shift(-h)
        future_precip_sum = g["precipitation"].transform(lambda s: s.shift(-1).rolling(h, min_periods=h).sum()) if "precipitation" in out.columns else pd.Series(np.nan, index=out.index)
        future_humidity = g["humidity"].shift(-h) if "humidity" in out.columns else pd.Series(np.nan, index=out.index)
        future_dew = g["dew_point"].shift(-h) if "dew_point" in out.columns else pd.Series(np.nan, index=out.index)
        label = (
            future_temp.between(-2, 2).fillna(False)
            & (future_precip_sum.fillna(0) > CONFIG["precip_threshold"])
            & (future_humidity.fillna(0) >= 75)
            & ((future_temp - future_dew).abs().fillna(999) <= 2)
        )
        label = label | ((out["temperature"] <= 0) & (future_temp > 0)).fillna(False)
        out[f"ice_target_t_plus_{h}h"] = label.astype(int)
    return out


def collect_available_targets(df: pd.DataFrame, mode: str) -> List[Tuple[str, str, str, int]]:
    targets = []
    if mode in {"both", "weather"}:
        for h in CONFIG["weather_horizons"]:
            targets.append(("temperature", f"temperature_t_plus_{h}h", "regression", h))
            targets.append(("wind", f"wind_t_plus_{h}h", "regression", h))
            if "precipitation" in df.columns:
                targets.append(("precip_amount", f"precip_amount_t_plus_{h}h", "regression", h))
                targets.append(("precip_event", f"precip_event_t_plus_{h}h", "classification", h))
            if "humidity" in df.columns:
                targets.append(("humidity", f"humidity_t_plus_{h}h", "regression", h))
            if "pressure" in df.columns:
                targets.append(("pressure", f"pressure_t_plus_{h}h", "regression", h))
    if mode in {"both", "ice"}:
        for h in CONFIG["ice_horizons"]:
            targets.append(("ice", f"ice_target_t_plus_{h}h", "classification", h))
    return targets


# =========================
# SPLITS / METRICS / MODELS
# =========================


@dataclass
class FoldSplit:
    fold: int
    train_idx: np.ndarray
    valid_idx: np.ndarray
    train_start: Any
    train_end: Any
    valid_start: Any
    valid_end: Any


def make_rolling_folds(df: pd.DataFrame, n_folds: int, train_min_size: int, valid_size: int, step_size: int, optional_gap: int = 0) -> List[FoldSplit]:
    ts = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    unique_ts = pd.Index(ts.dropna().sort_values().unique())
    if len(unique_ts) < train_min_size + valid_size + 1:
        raise ValueError("Not enough time points for rolling CV.")
    starts = list(range(train_min_size + optional_gap, len(unique_ts) - valid_size + 1, step_size))
    if len(starts) > n_folds:
        starts = starts[-n_folds:]
    folds = []
    for i, val_start_idx in enumerate(starts):
        val_end_idx = val_start_idx + valid_size
        train_end_idx = val_start_idx - optional_gap
        if val_end_idx > len(unique_ts):
            break
        train_end_time = unique_ts[train_end_idx - 1]
        valid_start_time = unique_ts[val_start_idx]
        valid_end_time = unique_ts[val_end_idx - 1]
        train_idx = np.flatnonzero((ts <= train_end_time).to_numpy())
        valid_idx = np.flatnonzero(((ts >= valid_start_time) & (ts <= valid_end_time)).to_numpy())
        folds.append(FoldSplit(i, train_idx, valid_idx, unique_ts[0], train_end_time, valid_start_time, valid_end_time))
    if not folds:
        raise ValueError("Could not create rolling folds.")
    return folds


def train_holdout_split(df: pd.DataFrame, holdout_size: int) -> Tuple[np.ndarray, np.ndarray, Any, Any]:
    ts = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    unique_ts = pd.Index(ts.dropna().sort_values().unique())
    if len(unique_ts) <= holdout_size:
        holdout_size = max(1, len(unique_ts) // 5)
    holdout_start_idx = len(unique_ts) - holdout_size
    holdout_start_time = unique_ts[holdout_start_idx]
    holdout_end_time = unique_ts[-1]
    train_idx = np.flatnonzero((ts < holdout_start_time).to_numpy())
    holdout_idx = np.flatnonzero((ts >= holdout_start_time).to_numpy())
    return train_idx, holdout_idx, holdout_start_time, holdout_end_time


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-8)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    mse = float(mean_squared_error(y_true, y_pred))
    return {"mae": float(mean_absolute_error(y_true, y_pred)), "rmse": float(np.sqrt(mse)), "smape": float(smape(y_true, y_pred))}


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_hat = (y_prob >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def threshold_sweep(y_true, y_prob, thresholds: Optional[List[float]] = None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = list(np.round(np.linspace(0.05, 0.95, 19), 2))
    rows = []
    for t in thresholds:
        m = classification_metrics(y_true, y_prob, threshold=float(t))
        rows.append({"threshold": float(t), **m})
    return pd.DataFrame(rows)


def confusion_counts(y_true, y_prob, threshold=0.5) -> Dict[str, int]:
    from sklearn.metrics import confusion_matrix

    y_hat = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(np.asarray(y_true).astype(int), y_hat, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _score_direction(metric: str) -> str:
    return "min" if metric in {"rmse", "mae", "smape"} else "max"


def _select_feature_columns(df: pd.DataFrame, target_cols: List[str]) -> List[str]:
    drop = {"datetime", "target_mode", "ice_label"}
    drop.update(target_cols)
    drop.update([c for c in df.columns if "_t_plus_" in c])
    cols = []
    for c in df.columns:
        if c in drop:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]) or df[c].dtype == object:
            cols.append(c)
    return cols


def _make_design_matrix(train_X: pd.DataFrame, valid_X: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    combined = pd.concat([train_X, valid_X], axis=0, ignore_index=True)
    combined = combined.replace([np.inf, -np.inf], np.nan)
    combined = pd.get_dummies(combined, dummy_na=True)
    train = combined.iloc[: len(train_X)].reset_index(drop=True)
    valid = combined.iloc[len(train_X) :].reset_index(drop=True)
    return train, valid, list(combined.columns)


def _fit_model(model_name: str, task_type: str, X_train: pd.DataFrame, y_train: pd.Series, use_gpu: bool = False):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    name = model_name.lower()

    if task_type == "classification" and name == "logistic_regression":
        model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler(with_mean=False)), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
        model.fit(X_train, y_train)
        return model

    if task_type == "regression" and name == "ridge":
        model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler(with_mean=False)), ("reg", Ridge(alpha=1.0))])
        model.fit(X_train, y_train)
        return model

    if name == "lightgbm":
        try:
            import lightgbm as lgb

            model = (
                lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=42, device="gpu" if use_gpu else "cpu")
                if task_type == "classification"
                else lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=42, device="gpu" if use_gpu else "cpu")
            )
            model.fit(X_train, y_train)
            return model
        except Exception as exc:
            log(f"WARNING: LightGBM unavailable or GPU failed, skipping: {exc}")
            return None

    if name == "xgboost":
        try:
            import xgboost as xgb

            model = (
                xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9, tree_method="hist", device="cuda" if use_gpu else "cpu", random_state=42)
                if task_type == "classification"
                else xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9, tree_method="hist", device="cuda" if use_gpu else "cpu", random_state=42)
            )
            model.fit(X_train, y_train)
            return model
        except Exception as exc:
            log(f"WARNING: XGBoost unavailable or GPU failed, skipping: {exc}")
            return None

    if name == "catboost":
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor

            model = (
                CatBoostClassifier(iterations=500, learning_rate=0.05, depth=8, loss_function="Logloss", verbose=False, random_seed=42, task_type="GPU" if use_gpu else "CPU")
                if task_type == "classification"
                else CatBoostRegressor(iterations=500, learning_rate=0.05, depth=8, loss_function="RMSE", verbose=False, random_seed=42, task_type="GPU" if use_gpu else "CPU")
            )
            model.fit(X_train, y_train)
            return model
        except Exception as exc:
            log(f"WARNING: CatBoost unavailable or GPU failed, skipping: {exc}")
            return None

    if task_type == "classification":
        model = HistGradientBoostingClassifier(random_state=42)
    else:
        model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train)
    return model


def _predict(model, X: pd.DataFrame, task_type: str):
    if task_type == "classification":
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        if hasattr(model, "decision_function"):
            s = model.decision_function(X)
            return 1 / (1 + np.exp(-s))
        return model.predict(X)
    return np.asarray(model.predict(X))


def _naive_predict(train_df: pd.DataFrame, valid_df: pd.DataFrame, base_col: str, lag: int) -> np.ndarray:
    lag_col = f"{base_col}_lag_{lag}h"
    if lag_col in valid_df.columns:
        return valid_df[lag_col].to_numpy()
    if base_col in train_df.columns and not train_df.empty:
        last_vals = train_df.groupby("entity_id", sort=False)[base_col].last()
        return valid_df["entity_id"].map(last_vals).to_numpy()
    return np.full(len(valid_df), np.nan)


def _feature_importance_frame(model, feature_names: List[str], model_name: str, target_key: str, horizon: int, task_key: str) -> pd.DataFrame:
    if model is None:
        return pd.DataFrame()
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = getattr(model, "feature_importances_")
    elif hasattr(model, "booster_") and hasattr(model.booster_, "feature_importance"):
        importances = model.booster_.feature_importance(importance_type="gain")
    elif hasattr(model, "get_feature_importance"):
        try:
            importances = model.get_feature_importance()
        except Exception:
            importances = None
    if importances is None:
        return pd.DataFrame()
    arr = np.asarray(importances).ravel()
    n = min(len(arr), len(feature_names))
    return pd.DataFrame({"task_key": task_key, "target_key": target_key, "horizon": horizon, "model_name": model_name, "feature": feature_names[:n], "importance": arr[:n]}).sort_values("importance", ascending=False)


def _choose_mode(df: pd.DataFrame) -> str:
    rows = len(df)
    days = df["datetime"].dt.normalize().nunique() if "datetime" in df.columns else 0
    has_exogenous = any(c.endswith("_forecast") for c in df.columns) or any(c.endswith("_reanalysis") for c in df.columns)
    if rows < max(24 * 30, CONFIG["train_min_size"] // 2) or days < 30:
        return "zero_shot_mode"
    if has_exogenous:
        return "hybrid_mode"
    return "train_mode"


def _best_metric_direction(task_type: str) -> str:
    return "min" if task_type == "regression" else "max"


def _base_col_for_target_key(target_key: str) -> str:
    if target_key == "temperature":
        return "temperature"
    if target_key == "wind":
        return "wind_speed"
    if target_key in {"humidity", "pressure"}:
        return target_key
    return "precipitation"


def _select_winner(fold_metrics: pd.DataFrame, target_col: str, task_type: str) -> Tuple[Optional[Dict[str, Any]], str]:
    metric = CONFIG["winner_metric"][task_type]
    subset = fold_metrics[fold_metrics["target_col"] == target_col].copy()
    if subset.empty or metric not in subset.columns:
        return None, "no results"
    grouped = subset.groupby("model_name", as_index=False)[metric].mean().sort_values(metric, ascending=(task_type == "regression"))
    if grouped.empty:
        return None, "no results"
    winner = grouped.iloc[0].to_dict()
    note = "only one model"
    if len(grouped) > 1:
        second = grouped.iloc[1][metric]
        best = grouped.iloc[0][metric]
        gap = abs(second - best)
        note = "small difference" if gap <= max(1e-6, abs(best) * 0.03) else "clear winner"
    return winner, note


def benchmark_target(df: pd.DataFrame, target_col: str, target_key: str, task_type: str, horizon: int, folds: List[FoldSplit], mode: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model_names = CONFIG["model_sets"]["regression"] if task_type == "regression" else CONFIG["model_sets"]["classification"]
    if mode == "zero_shot_mode":
        model_names = CONFIG["model_sets"]["zero_shot_regression"] if task_type == "regression" else CONFIG["model_sets"]["zero_shot_classification"]

    feature_cols = _select_feature_columns(df, [target_col])
    feature_cols = [c for c in feature_cols if c in df.columns]
    rows = []
    fi_parts = []

    for fold in folds:
        train_df = df.iloc[fold.train_idx].copy()
        valid_df = df.iloc[fold.valid_idx].copy()
        train_sub = train_df.dropna(subset=[target_col]).copy()
        valid_sub = valid_df.dropna(subset=[target_col]).copy()
        if len(train_sub) < 20 or len(valid_sub) < 10:
            continue

        X_train_raw = train_sub[feature_cols]
        X_valid_raw = valid_sub[feature_cols]
        X_train, X_valid, dummy_cols = _make_design_matrix(X_train_raw, X_valid_raw)
        y_train = train_sub[target_col].copy()
        y_valid = valid_sub[target_col].copy()

        # Baselines first
        if task_type == "regression":
            base_col = _base_col_for_target_key(target_key)
            for model_name, preds in [
                ("last_value_naive", _naive_predict(train_sub, valid_sub, base_col, 1)),
                ("seasonal_naive_24h", _naive_predict(train_sub, valid_sub, base_col, 24)),
            ]:
                if np.all(np.isnan(preds)):
                    continue
                metrics = regression_metrics(y_valid, preds)
                rows.append({"target_key": target_key, "target_col": target_col, "task_type": task_type, "horizon": horizon, "model_name": model_name, "fold": fold.fold, **metrics})

        for model_name in model_names:
            if task_type == "regression" and model_name in {"last_value_naive", "seasonal_naive_24h"}:
                continue
            if task_type == "classification" and model_name == "ridge":
                continue
            model = _fit_model(model_name, task_type, X_train, y_train, use_gpu=False)
            if model is None:
                continue
            preds = _predict(model, X_valid, task_type)
            if task_type == "regression" and target_key == "precip_amount":
                preds = np.clip(preds, 0, None)
            metrics = classification_metrics(y_valid, preds) if task_type == "classification" else regression_metrics(y_valid, preds)
            row = {"target_key": target_key, "target_col": target_col, "task_type": task_type, "horizon": horizon, "model_name": model_name, "fold": fold.fold, **metrics}
            if task_type == "classification":
                sweep = threshold_sweep(y_valid, preds)
                best = sweep.sort_values("f1", ascending=False).iloc[0].to_dict()
                row["best_threshold"] = float(best["threshold"])
                row["best_f1"] = float(best["f1"])
            rows.append(row)
            fi = _feature_importance_frame(model, X_train.columns.tolist(), model_name, target_key, horizon, target_key)
            if not fi.empty:
                fi_parts.append(fi)

            model_dir = ensure_dir(Path(CONFIG["output_root"]) / "models" / target_key / target_col / model_name / f"fold_{fold.fold}")
            try:
                import joblib

                joblib.dump({"model": model, "raw_feature_columns": feature_cols, "dummy_feature_columns": dummy_cols, "model_name": model_name, "task_type": task_type, "target_col": target_col, "target_key": target_key, "horizon": horizon}, model_dir / "model.joblib")
            except Exception as exc:
                log(f"WARNING: could not save model {model_name} for {target_col} fold {fold.fold}: {exc}")

            pred_df = valid_sub[["datetime", "entity_id"]].copy()
            pred_df["target_key"] = target_key
            pred_df["target_col"] = target_col
            pred_df["model_name"] = model_name
            pred_df["fold"] = fold.fold
            pred_df["y_true"] = y_valid.values
            pred_df["y_pred"] = preds
            pred_df["task_type"] = task_type
            pred_df["horizon"] = horizon
            if CONFIG["save_outputs"]:
                pred_dir = ensure_dir(Path(CONFIG["output_root"]) / "predictions")
                pred_df.to_csv(pred_dir / f"{target_key}_{horizon}h_{model_name}_fold{fold.fold}.csv", index=False)

    return pd.DataFrame(rows), pd.concat(fi_parts, ignore_index=True) if fi_parts else pd.DataFrame()


def build_leaderboard(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    if fold_metrics.empty:
        return pd.DataFrame()
    metric_cols = [c for c in ["mae", "rmse", "smape", "f1", "precision", "recall", "pr_auc", "roc_auc", "brier"] if c in fold_metrics.columns]
    rows = []
    for keys, g in fold_metrics.groupby(["target_key", "target_col", "task_type", "horizon", "model_name"], dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {"target_key": keys[0], "target_col": keys[1], "task_type": keys[2], "horizon": keys[3], "model_name": keys[4], "folds": len(g)}
        for c in metric_cols:
            row[f"mean_{c}"] = float(g[c].mean())
            row[f"std_{c}"] = float(g[c].std(ddof=0)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    if fold_metrics.empty:
        return pd.DataFrame()
    metric_cols = [c for c in ["mae", "rmse", "smape", "f1", "precision", "recall", "pr_auc", "roc_auc", "brier"] if c in fold_metrics.columns]
    rows = []
    for keys, g in fold_metrics.groupby(["target_key", "target_col", "model_name"], dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {"target_key": keys[0], "target_col": keys[1], "model_name": keys[2], "folds": len(g)}
        for c in metric_cols:
            row[f"mean_{c}"] = float(g[c].mean())
            row[f"std_{c}"] = float(g[c].std(ddof=0)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def choose_winners(fold_metrics: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    winners = {}
    if fold_metrics.empty:
        return winners
    for target_col, g in fold_metrics.groupby("target_col", dropna=False):
        task_type = g["task_type"].iloc[0]
        metric = CONFIG["winner_metric"][task_type]
        grp = g.groupby("model_name", as_index=False)[metric].mean().sort_values(metric, ascending=(task_type == "regression"))
        if grp.empty:
            continue
        horizon = int(g["horizon"].iloc[0]) if "horizon" in g.columns and g["horizon"].notna().any() else None
        best = grp.iloc[0].to_dict()
        note = "only one model"
        if len(grp) > 1:
            second = grp.iloc[1][metric]
            gap = abs(second - best[metric])
            note = "small difference" if gap <= max(1e-6, abs(best[metric]) * 0.03) else "clear winner"
        winners[target_col] = {"winner_model": best["model_name"], "metric": metric, "score": float(best[metric]), "note": note, "task_type": task_type, "horizon": horizon}
    return winners


def _final_target_frame(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    keep_target_cols = [c for c in df.columns if c == target_col or c.startswith("ice_target_t_plus_") or c.startswith("precip_") or c.startswith("temperature_t_plus_") or c.startswith("wind_t_plus_") or c.startswith("humidity_t_plus_") or c.startswith("pressure_t_plus_")]
    return df.copy()


def fit_final_models(train_df: pd.DataFrame, winners: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], pd.DataFrame]:
    import joblib

    final_meta = {}
    rows = []
    for target_col, info in winners.items():
        model_name = info["winner_model"]
        task_type = info["task_type"]
        feature_cols = _select_feature_columns(train_df, [target_col])
        train_sub = train_df.dropna(subset=[target_col]).copy()
        if task_type == "regression" and target_col.startswith("precip_amount"):
            train_sub = train_sub[train_sub[target_col] > 0].copy()
        if len(train_sub) < 20:
            log(f"Skipping final fit for {target_col}: insufficient rows.")
            continue
        X_raw = train_sub[feature_cols]
        X_train, _, dummy_cols = _make_design_matrix(X_raw, X_raw.iloc[:0])
        y = train_sub[target_col].copy()
        model = None
        if model_name in {"last_value_naive", "seasonal_naive_24h"}:
            model = {"baseline": model_name, "base_col": "temperature" if target_col.startswith("temperature") else "wind_speed" if target_col.startswith("wind") else "precipitation"}
        else:
            model = _fit_model(model_name, task_type, X_train, y.astype(int) if task_type == "classification" else y, use_gpu=False)
        if model is None:
            continue
        out_dir = ensure_dir(Path(CONFIG["output_root"]) / "models" / "final" / target_col)
        payload = {
            "model": model,
            "raw_feature_columns": feature_cols,
            "dummy_feature_columns": dummy_cols,
            "model_name": model_name,
            "task_type": task_type,
            "target_col": target_col,
            "horizon": info.get("horizon"),
        }
        joblib.dump(payload, out_dir / "final_model.joblib")
        final_meta[target_col] = {
            "model_name": model_name,
            "task_type": task_type,
            "raw_feature_columns": feature_cols,
            "dummy_feature_columns": dummy_cols,
            "model_path": str(out_dir / "final_model.joblib"),
            "horizon": info.get("horizon"),
            "target_mode": "supervised" if "ice_label" in train_df.columns and train_df["ice_label"].notna().any() else "weak_label",
        }
        rows.append({"target_col": target_col, **final_meta[target_col]})
    return final_meta, pd.DataFrame(rows)


def _predict_from_payload(payload: Dict[str, Any], rows: pd.DataFrame, target_col: str) -> np.ndarray:
    model = payload["model"]
    model_name = payload["model_name"]
    task_type = payload["task_type"]
    raw_feature_columns = payload.get("raw_feature_columns", [])
    dummy_feature_columns = payload.get("dummy_feature_columns", [])
    if model_name in {"last_value_naive", "seasonal_naive_24h"}:
        base_col = _base_col_for_target_key("temperature" if target_col.startswith("temperature") else "wind" if target_col.startswith("wind") else "humidity" if target_col.startswith("humidity") else "pressure" if target_col.startswith("pressure") else "precip_amount" if "precip_amount" in target_col else "precipitation")
        lag = 1 if model_name == "last_value_naive" else 24
        lag_col = f"{base_col}_lag_{lag}h"
        if lag_col in rows.columns:
            return rows[lag_col].to_numpy()
        return rows[base_col].to_numpy()
    raw_frame = rows.reindex(columns=raw_feature_columns)
    X = pd.get_dummies(raw_frame, dummy_na=True)
    X = X.reindex(columns=dummy_feature_columns, fill_value=0)
    return _predict(model, X, task_type)


def holdout_evaluation(train_df: pd.DataFrame, holdout_df: pd.DataFrame, final_meta: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    import joblib

    rows = []
    pred_parts = []
    for target_col, meta in final_meta.items():
        payload = joblib.load(meta["model_path"])
        valid = holdout_df.dropna(subset=[target_col]).copy()
        if valid.empty:
            continue
        preds = _predict_from_payload(payload, valid, target_col)
        if meta["task_type"] == "regression" and target_col.startswith("precip_amount"):
            preds = np.clip(preds, 0, None)
        if meta["task_type"] == "classification":
            metrics = classification_metrics(valid[target_col], preds)
            sweep = threshold_sweep(valid[target_col], preds)
            best = sweep.sort_values("f1", ascending=False).iloc[0].to_dict()
            metrics["best_threshold"] = float(best["threshold"])
            metrics["best_f1"] = float(best["f1"])
        else:
            metrics = regression_metrics(valid[target_col], preds)
        rows.append({"target_col": target_col, "model_name": meta["model_name"], "task_type": meta["task_type"], "horizon": meta["horizon"], **metrics})
        p = valid[["datetime", "entity_id"]].copy()
        p["target_col"] = target_col
        p["model_name"] = meta["model_name"]
        p["task_type"] = meta["task_type"]
        p["horizon"] = meta["horizon"]
        p["y_true"] = valid[target_col].values
        p["y_pred"] = preds
        pred_parts.append(p)
    return pd.DataFrame(rows), pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()


def forecast_latest(train_df: pd.DataFrame, final_meta: Dict[str, Any]) -> pd.DataFrame:
    import joblib

    latest = train_df.sort_values(["entity_id", "datetime"]).groupby("entity_id", as_index=False).tail(1).copy()
    generated_at = pd.Timestamp.now(tz="UTC").isoformat()
    rows = []
    threshold_map = {}
    metadata_path = Path(CONFIG["output_root"]) / "metrics" / "holdout_metrics.csv"
    if metadata_path.exists():
        try:
            prev_holdout = pd.read_csv(metadata_path)
            if {"target_col", "best_threshold"}.issubset(prev_holdout.columns):
                threshold_map = (
                    prev_holdout.dropna(subset=["best_threshold"])
                    .groupby("target_col", as_index=False)["best_threshold"]
                    .mean()
                    .set_index("target_col")["best_threshold"]
                    .to_dict()
                )
        except Exception as exc:
            log(f"WARNING: could not read holdout thresholds for forecast output: {exc}")
    for target_col, meta in final_meta.items():
        payload = joblib.load(meta["model_path"])
        preds = _predict_from_payload(payload, latest, target_col)
        target_key = "ice" if target_col.startswith("ice_target") else target_col.split("_t_plus_")[0]
        target_name_map = {
            "temperature": "temperature_2m",
            "wind": "wind_speed_10m",
            "precip_amount": "precipitation",
            "precip_event": "precipitation_event",
            "humidity": "relative_humidity_2m",
            "pressure": "surface_pressure",
            "ice": "ice_risk",
        }
        unit_map = {
            "temperature": "degC",
            "wind": "m/s",
            "precip_amount": "mm",
            "precip_event": "binary",
            "humidity": "%",
            "pressure": "hPa",
            "ice": "probability",
        }
        city_name = latest["city_name"].iloc[0] if "city_name" in latest.columns and latest["city_name"].notna().any() else CONFIG["city_name"]
        for i, (_, r) in enumerate(latest.iterrows()):
            threshold = float(threshold_map.get(target_col, 0.5)) if meta["task_type"] == "classification" else None
            risk_class = None
            if meta["task_type"] == "classification":
                if preds[i] >= (threshold if threshold is not None else 0.5):
                    risk_class = "high"
                elif preds[i] >= 0.5 * (threshold if threshold is not None else 0.5):
                    risk_class = "medium"
                else:
                    risk_class = "low"
            rows.append(
                {
                    "entity_id": r["entity_id"],
                    "city_name": city_name,
                    "forecast_generated_at_utc": generated_at,
                    "source_context_time_utc": pd.Timestamp(r["datetime"]).isoformat(),
                    "target_col": target_col,
                    "target_key": target_key,
                    "target_name": target_name_map.get(target_key, target_key),
                    "horizon_hours": int(meta["horizon"]),
                    "prediction": float(preds[i]),
                    "prediction_type": "probability" if meta["task_type"] == "classification" else "value",
                    "unit": unit_map.get(target_key, ""),
                    "model_name": meta["model_name"],
                    "task_type": meta["task_type"],
                    "target_mode": meta.get("target_mode"),
                    "forecast_issue_time_used": pd.Timestamp(r["selected_forecast_issue_time"]).isoformat() if "selected_forecast_issue_time" in r and pd.notna(r["selected_forecast_issue_time"]) else None,
                    "lead_hours": float(r["lead_time_hours"]) if "lead_time_hours" in r and pd.notna(r["lead_time_hours"]) else None,
                    "recommended_threshold": threshold,
                    "risk_class": risk_class,
                    "risk_probability": float(preds[i]) if meta["task_type"] == "classification" else None,
                }
            )
    return pd.DataFrame(rows)


def build_frontend_payloads(forecast_df: pd.DataFrame, holdout_results: pd.DataFrame, mode: str, data: Dict[str, Any], winners: Dict[str, Dict[str, Any]], feature_cols: Dict[str, Any]) -> Tuple[Path, Path]:
    pred_dir = ensure_dir(Path(CONFIG["output_root"]) / "predictions")
    generated_at = pd.Timestamp.now(tz="UTC").isoformat()
    entities = []
    if not forecast_df.empty:
        for entity_id, g in forecast_df.groupby("entity_id", dropna=False):
            horizons = []
            for h, gh in g.groupby("horizon_hours", dropna=False):
                targets = {}
                for _, row in gh.iterrows():
                    targets[row["target_name"]] = {
                        "prediction": float(row["prediction"]),
                        "prediction_type": row["prediction_type"],
                        "unit": row["unit"],
                        "model_name": row["model_name"],
                        "target_mode": row["target_mode"],
                    }
                horizons.append({"horizon_hours": int(h), "targets": targets})
            entities.append({"entity_id": entity_id, "forecasts": horizons})
    forecast_payload = {"generated_at": generated_at, "entities": entities}
    summary_payload = {
        "project_name": "Weather + Ice Risk MVP",
        "mode_selected": mode,
        "data_summary": source_availability_summary(data),
        "targets_trained": sorted(set(forecast_df["target_col"].dropna().unique())) if not forecast_df.empty else [],
        "horizons": sorted(set(int(x) for x in forecast_df["horizon_hours"].dropna().unique())) if not forecast_df.empty else [],
        "best_models": winners,
        "holdout_summary": holdout_results.to_dict(orient="records"),
        "notes": [
            "Forecast tables are generated from the latest available entity context row.",
            "Probability targets are used for precipitation event and ice risk.",
        ],
    }
    forecast_payload_path = pred_dir / "frontend_forecast_payload.json"
    summary_payload_path = pred_dir / "frontend_summary_payload.json"
    _save_json(forecast_payload, forecast_payload_path)
    _save_json(summary_payload, summary_payload_path)
    return forecast_payload_path, summary_payload_path


# =========================
# PLOTS / REPORTING
# =========================


def plot_actual_vs_predicted(df: pd.DataFrame, path: Path, title: str) -> None:
    if plt is None or df.empty or "y_true" not in df.columns or "y_pred" not in df.columns:
        return
    plt.figure(figsize=(10, 4))
    n = min(200, len(df))
    plt.plot(df["y_true"].values[:n], label="actual")
    plt.plot(df["y_pred"].values[:n], label="pred")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_residual_hist(df: pd.DataFrame, path: Path, title: str) -> None:
    if plt is None or df.empty or "y_true" not in df.columns or "y_pred" not in df.columns:
        return
    residuals = df["y_pred"] - df["y_true"]
    plt.figure(figsize=(8, 4))
    plt.hist(residuals.dropna().values, bins=30)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_leaderboard_bar(leaderboard: pd.DataFrame, path: Path) -> None:
    if plt is None or leaderboard.empty:
        return
    metric_col = "mean_rmse" if "mean_rmse" in leaderboard.columns else "mean_pr_auc" if "mean_pr_auc" in leaderboard.columns else None
    if metric_col is None:
        return
    grp = leaderboard.groupby("model_name", as_index=True)[metric_col].mean()
    plt.figure(figsize=(10, 4))
    grp.sort_values(ascending=(metric_col == "mean_rmse")).plot(kind="bar")
    plt.title("Leaderboard")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(fi: pd.DataFrame, path: Path) -> None:
    if plt is None or fi.empty:
        return
    top = fi.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False).head(20)
    plt.figure(figsize=(10, 6))
    plt.barh(top["feature"][::-1], top["importance"][::-1])
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_pr_curve(y_true, y_prob, path: Path) -> None:
    if plt is None or len(np.unique(y_true)) < 2:
        return
    from sklearn.metrics import precision_recall_curve

    p, r, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(r, p)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curve")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_threshold_sweep_df(sweep_df: pd.DataFrame, path: Path) -> None:
    if plt is None or sweep_df.empty:
        return
    plt.figure(figsize=(8, 5))
    plt.plot(sweep_df["threshold"], sweep_df["precision"], label="precision")
    plt.plot(sweep_df["threshold"], sweep_df["recall"], label="recall")
    plt.plot(sweep_df["threshold"], sweep_df["f1"], label="f1")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Sweep")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def generate_report(
    data: Dict[str, Any],
    merged: pd.DataFrame,
    missingness: pd.DataFrame,
    recognized_columns: Dict[str, List[str]],
    mode: str,
    fold_metrics: pd.DataFrame,
    leaderboard: pd.DataFrame,
    holdout_results: pd.DataFrame,
    forecast_df: pd.DataFrame,
    winners: Dict[str, Dict[str, Any]],
    model_metadata: Dict[str, Any],
) -> Path:
    lines = ["# Weather + Ice Risk MVP Report", ""]
    source_avail = source_availability_summary(data)
    lines.extend(["## Project Goal", "- Hackathon-ready weather forecasting plus optional ice risk modeling in a single one-file pipeline.", "", "## Data Sources Found"])
    for src, info in source_avail.items():
        lines.append(f"- {src}: {'available' if info['available'] else 'missing'} | rows={info['rows']} | entities={info['entities']} | range={info['date_min']} -> {info['date_max']}")
    lines.extend(["", "## Files Loaded"])
    if data.get("files_loaded"):
        for f in data["files_loaded"]:
            lines.append(f"- {f}")
    else:
        lines.append("- none")
    lines.extend(["", "## Recognized Columns"])
    for kind, cols in recognized_columns.items():
        lines.append(f"- {kind}: {', '.join(cols) if cols else 'none'}")
    lines.extend(["", "## Coverage Summary"])
    lines.append(f"- row_count: {len(merged):,}")
    lines.append(f"- entity_count: {merged['entity_id'].nunique() if 'entity_id' in merged.columns else 0}")
    lines.append(f"- date_range: {merged['datetime'].min()} -> {merged['datetime'].max()}")
    lines.extend(["", "## Missingness Summary"])
    if missingness is not None and not missingness.empty:
        top_missing = missingness.sort_values("missing_pct", ascending=False).head(20)
        for _, r in top_missing.iterrows():
            lines.append(f"- {r['table']}.{r['column']}: {r['missing_pct']:.1f}% missing")
    else:
        lines.append("- none")
    lines.extend(["", "## Selected Mode"])
    lines.append(f"- {mode}")
    lines.extend(["", "## Targets Actually Trained"])
    target_cols = sorted(fold_metrics["target_col"].dropna().unique()) if not fold_metrics.empty else []
    lines.append("- " + (", ".join(target_cols) if target_cols else "none"))
    lines.extend(["", "## Horizons Trained"])
    horizons = sorted(set(map(str, fold_metrics["horizon"].dropna().astype(int).unique()))) if not fold_metrics.empty else []
    lines.append("- " + (", ".join(horizons) if horizons else "none"))
    lines.extend(["", "## Validation Protocol", f"- rolling time CV with {CONFIG['n_folds']} folds, train_min_size={CONFIG['train_min_size']}, valid_size={CONFIG['valid_size']}, step_size={CONFIG['step_size']}, gap_size={CONFIG['gap_size']}"])
    lines.extend(["", "## Final Holdout Protocol", f"- holdout is the last {CONFIG['final_holdout_size']} hourly steps of the timeline"])
    lines.extend(["", "## Models Compared"])
    if not leaderboard.empty:
        for m in sorted(leaderboard["model_name"].dropna().unique()):
            lines.append(f"- {m}")
    else:
        lines.append("- none")
    lines.extend(["", "## Skipped Models With Reasons"])
    if model_metadata.get("skipped_models"):
        for s in model_metadata["skipped_models"]:
            lines.append(f"- {s}")
    else:
        lines.append("- none")
    lines.extend(["", "## CV Leaderboard"])
    if leaderboard.empty:
        lines.append("- no CV leaderboard")
    else:
        for _, r in leaderboard.sort_values(["target_col", "model_name"]).iterrows():
            metric_cols = [c for c in leaderboard.columns if c.startswith("mean_")]
            metric_text = ", ".join([f"{c}={r[c]:.4f}" for c in metric_cols if pd.notna(r[c])])
            lines.append(f"- {r['target_col']} / {r['model_name']} | {metric_text}")
    lines.extend(["", "## Holdout Leaderboard"])
    if holdout_results.empty:
        lines.append("- no holdout results")
    else:
        for _, r in holdout_results.iterrows():
            metric_text = ", ".join([f"{c}={r[c]:.4f}" for c in holdout_results.columns if c.startswith(("mae", "rmse", "smape", "f1", "precision", "recall", "pr_auc", "roc_auc", "brier")) and pd.notna(r[c])])
            lines.append(f"- {r['target_col']} / {r['model_name']} | {metric_text}")
    lines.extend(["", "## Best Model Per Target + Horizon"])
    for target_col, info in winners.items():
        lines.append(f"- {target_col}: {info['winner_model']} ({info['note']})")
    lines.extend(["", "## Forecast Output Description"])
    lines.append(f"- output/predictions/final_forecast.csv contains {len(forecast_df):,} rows if predictions were generated.")
    lines.append("- Schema: entity_id, city_name, forecast_generated_at_utc, source_context_time_utc, horizon_hours, target_name, prediction, model_name, prediction_type, unit, target_mode, forecast_issue_time_used, lead_hours.")
    lines.extend(["", "## Frontend Handoff Note", "- See FRONTEND_HANDOFF.md for the API payload examples and dashboard mapping."])
    lines.extend(["", "## Caveats", "- No random split was used.", "- Forecast join is leakage-safe by selected forecast_issue_time <= observation time.", "- Weak-label ice mode is heuristic and should be replaced by true labels when available.", "- Optional models are skipped gracefully when packages or GPU backends are unavailable."])
    lines.extend(["", "## Next Steps", "- Add more source adapters when data access is available.", "- Tune hyperparameters on a larger training window.", "- Replace the weak-label pipeline with supervised road or city incident labels if provided."])
    report_path = ensure_dir(Path(CONFIG["output_root"])) / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


# =========================
# ORCHESTRATION
# =========================


def _save_json(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def setup_data() -> Dict[str, Any]:
    paths = {
        "root": ensure_dir(CONFIG["output_root"]),
        "metrics": ensure_dir(Path(CONFIG["output_root"]) / "metrics"),
        "predictions": ensure_dir(Path(CONFIG["output_root"]) / "predictions"),
        "figures": ensure_dir(Path(CONFIG["output_root"]) / "figures"),
        "models": ensure_dir(Path(CONFIG["output_root"]) / "models"),
        "reports": ensure_dir(Path(CONFIG["output_root"]) / "reports"),
    }
    data = load_input_data(require_observations=False)
    source_summary = source_availability_summary(data)
    recognized_columns = {
        "observations": list(data["observations"].columns) if data.get("observations") is not None else [],
        "forecast": list(data["forecast"].columns) if data.get("forecast") is not None else [],
        "era5": list(data["era5"].columns) if data.get("era5") is not None else [],
        "ice_labels": list(data["ice_labels"].columns) if data.get("ice_labels") is not None else [],
    }
    _save_json(source_summary, paths["metrics"] / "source_availability.json")
    _save_json(recognized_columns, paths["metrics"] / "recognized_columns.json")
    return {"data": data, "source_summary": source_summary, "recognized_columns": recognized_columns}


def build_dataset() -> Dict[str, Any]:
    setup = setup_data()
    data = setup["data"]
    if data.get("observations") is None or getattr(data.get("observations"), "empty", True):
        raise FileNotFoundError("build_dataset requires observations. Upload observations.csv/xlsx or configure a usable source first.")
    merged, missingness = preprocess_all(data)
    engineered = engineer_features(merged)
    engineered = build_weather_targets(engineered, CONFIG["weather_horizons"])
    if CONFIG.get("task_mode") in {"both", "ice"}:
        engineered = build_ice_targets(engineered, CONFIG["ice_horizons"])
    metrics_dir = ensure_dir(Path(CONFIG["output_root"]) / "metrics")
    merged.to_csv(metrics_dir / "merged_dataset.csv", index=False)
    engineered.head(2000).to_csv(metrics_dir / "engineered_dataset_preview.csv", index=False)
    missingness.to_csv(metrics_dir / "missingness_report.csv", index=False)
    _save_json(setup["recognized_columns"], metrics_dir / "recognized_columns.json")
    _save_json(setup["source_summary"], metrics_dir / "source_availability.json")
    return {
        "data": data,
        "merged": merged,
        "engineered": engineered,
        "missingness": missingness,
        "recognized_columns": setup["recognized_columns"],
        "source_summary": setup["source_summary"],
    }


def benchmark() -> Dict[str, Any]:
    bundle = build_dataset()
    engineered = bundle["engineered"].copy()
    mode = _choose_mode(engineered)
    train_idx, holdout_idx, holdout_start, holdout_end = train_holdout_split(engineered, CONFIG["final_holdout_size"])
    train_df = engineered.iloc[train_idx].copy()
    holdout_df = engineered.iloc[holdout_idx].copy()
    train_history = train_df.copy()
    train_start = str(train_history["datetime"].min()) if not train_history.empty else None
    train_end = str(train_history["datetime"].max()) if not train_history.empty else None

    if mode == "zero_shot_mode":
        log("Mode selected: zero_shot_mode. Training only baseline/cheap models.")
    elif mode == "hybrid_mode":
        log("Mode selected: hybrid_mode. Training classical ML models with exogenous covariates where available.")
    else:
        log("Mode selected: train_mode.")

    fold_metrics_parts = []
    fi_parts = []
    target_specs = collect_available_targets(train_df, CONFIG["task_mode"])
    for target_key, target_col, task_type, horizon in target_specs:
        if target_col not in train_df.columns:
            continue
        folds = make_rolling_folds(train_df, CONFIG["n_folds"], CONFIG["train_min_size"], CONFIG["valid_size"], CONFIG["step_size"], CONFIG["gap_size"])
        fm, fi = benchmark_target(train_df, target_col, target_key, task_type, horizon, folds, mode)
        if not fm.empty:
            fold_metrics_parts.append(fm)
        if not fi.empty:
            fi_parts.append(fi)

    fold_metrics = pd.concat(fold_metrics_parts, ignore_index=True) if fold_metrics_parts else pd.DataFrame()
    feature_importance = pd.concat(fi_parts, ignore_index=True) if fi_parts else pd.DataFrame()
    leaderboard = build_leaderboard(fold_metrics)
    winners = choose_winners(fold_metrics)
    final_meta, model_metadata_df = fit_final_models(train_history, winners)
    holdout_results, holdout_predictions = holdout_evaluation(train_history, holdout_df, final_meta)
    forecast_df = forecast_latest(engineered, final_meta)

    metrics_dir = ensure_dir(Path(CONFIG["output_root"]) / "metrics")
    pred_dir = ensure_dir(Path(CONFIG["output_root"]) / "predictions")
    fig_dir = ensure_dir(Path(CONFIG["output_root"]) / "figures")
    model_dir = ensure_dir(Path(CONFIG["output_root"]) / "models")
    report_dir = ensure_dir(Path(CONFIG["output_root"]) / "reports")

    fold_metrics.to_csv(metrics_dir / "metrics_per_fold.csv", index=False)
    fold_metrics.to_csv(metrics_dir / "fold_metrics.csv", index=False)
    summarize_metrics(fold_metrics).to_csv(metrics_dir / "metrics_summary.csv", index=False)
    leaderboard.to_csv(metrics_dir / "leaderboard.csv", index=False)
    holdout_results.to_csv(metrics_dir / "holdout_metrics.csv", index=False)
    holdout_results.to_csv(metrics_dir / "holdout_results.csv", index=False)
    if not feature_importance.empty:
        feature_importance.to_csv(metrics_dir / "feature_importance.csv", index=False)
    else:
        pd.DataFrame(columns=["task_key", "target_key", "horizon", "model_name", "feature", "importance"]).to_csv(metrics_dir / "feature_importance.csv", index=False)
    holdout_predictions.to_csv(pred_dir / "holdout_predictions.csv", index=False)
    forecast_df.to_csv(pred_dir / "final_forecast.csv", index=False)
    forecast_df.to_csv(pred_dir / "final_predictions.csv", index=False)
    _save_json({"generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "records": forecast_df.to_dict(orient="records")}, pred_dir / "final_forecast.json")
    # ice convenience file
    if not forecast_df.empty and "target_key" in forecast_df.columns:
        ice_df = forecast_df[forecast_df["target_key"].astype(str).str.startswith("ice")].copy()
        if not ice_df.empty:
            ice_df["risk_probability"] = ice_df["prediction"]
            ice_df.to_csv(pred_dir / "ice_predictions.csv", index=False)
        else:
            pd.DataFrame(columns=["entity_id", "city_name", "horizon_hours", "risk_probability", "recommended_threshold", "risk_class"]).to_csv(pred_dir / "ice_predictions.csv", index=False)
    else:
        pd.DataFrame(columns=["entity_id", "city_name", "horizon_hours", "risk_probability", "recommended_threshold", "risk_class"]).to_csv(pred_dir / "ice_predictions.csv", index=False)

    # plots
    plot_leaderboard_bar(leaderboard, fig_dir / "leaderboard_barplot.png")
    plot_feature_importance(feature_importance, fig_dir / "feature_importance.png")
    if not holdout_predictions.empty:
        for (target_col, model_name), g in holdout_predictions.groupby(["target_col", "model_name"], dropna=False):
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{target_col}_{model_name}")
            plot_actual_vs_predicted(g, fig_dir / f"holdout_actual_vs_pred_{safe}.png", f"Holdout actual vs predicted: {target_col} / {model_name}")
            plot_residual_hist(g, fig_dir / f"holdout_residuals_{safe}.png", f"Holdout residuals: {target_col} / {model_name}")
            if g["task_type"].iloc[0] == "classification":
                sweep = threshold_sweep(g["y_true"], g["y_pred"])
                sweep.to_csv(metrics_dir / f"threshold_sweep_{safe}.csv", index=False)
                plot_pr_curve(g["y_true"], g["y_pred"], fig_dir / f"pr_curve_{safe}.png")
                plot_threshold_sweep_df(sweep, fig_dir / f"threshold_sweep_{safe}.png")

    model_metadata = {
        "mode": mode,
        "train_start": train_start,
        "train_end": train_end,
        "holdout_start": str(holdout_start),
        "holdout_end": str(holdout_end),
        "winners": winners,
        "final_models": model_metadata_df.to_dict(orient="records"),
        "skipped_models": [
            "Chronos-2: optional stub disabled by default",
        ] + (["Tree models skipped in zero_shot_mode due to limited truth data"] if mode == "zero_shot_mode" else []),
    }
    _save_json(model_metadata, metrics_dir / "model_metadata.json")
    _save_json(model_metadata, model_dir / "model_metadata.json")
    _save_json(bundle["recognized_columns"], metrics_dir / "recognized_columns.json")
    _save_json(bundle["source_summary"], metrics_dir / "source_availability.json")
    bundle["missingness"].to_csv(metrics_dir / "missingness_report.csv", index=False)

    threshold_lookup = {}
    if not holdout_results.empty and "best_threshold" in holdout_results.columns:
        threshold_lookup = holdout_results.dropna(subset=["best_threshold"]).set_index("target_col")["best_threshold"].to_dict()
    model_metadata["thresholds"] = threshold_lookup
    _save_json(model_metadata, metrics_dir / "model_metadata.json")
    _save_json(model_metadata, model_dir / "model_metadata.json")

    build_frontend_payloads(forecast_df, holdout_results, mode, bundle["data"], winners, {"feature_columns": list(engineered.columns)})

    report_path = generate_report(
        bundle["data"],
        merged=engineered,
        missingness=bundle["missingness"],
        recognized_columns=bundle["recognized_columns"],
        mode=mode,
        fold_metrics=fold_metrics,
        leaderboard=leaderboard,
        holdout_results=holdout_results,
        forecast_df=forecast_df,
        winners=winners,
        model_metadata=model_metadata,
    )

    if CONFIG.get("chronos2", {}).get("enabled", False):
        log("Chronos-2 section is optional and currently skipped by default.")

    return {
        "data": bundle["data"],
        "merged": bundle["merged"],
        "engineered": engineered,
        "missingness": bundle["missingness"],
        "fold_metrics": fold_metrics,
        "leaderboard": leaderboard,
        "holdout_results": holdout_results,
        "holdout_predictions": holdout_predictions,
        "forecast_df": forecast_df,
        "feature_importance": feature_importance,
        "winners": winners,
        "model_metadata": model_metadata,
        "report_path": report_path,
        "mode": mode,
    }


def run_all() -> Dict[str, Any]:
    if CONFIG.get("run_install", True):
        install_requirements()
    return benchmark()


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def forecast() -> pd.DataFrame:
    bundle = build_dataset()
    metrics_dir = ensure_dir(Path(CONFIG["output_root"]) / "metrics")
    pred_dir = ensure_dir(Path(CONFIG["output_root"]) / "predictions")
    model_meta_path = metrics_dir / "model_metadata.json"
    if not model_meta_path.exists():
        log("No saved winner models found. Running benchmark first.")
        result = benchmark()
        return result["forecast_df"]

    meta = _load_json_if_exists(model_meta_path)
    final_models = meta.get("final_models", [])
    if not final_models:
        log("Saved model metadata is empty. Running benchmark first.")
        result = benchmark()
        return result["forecast_df"]

    final_meta = {row["target_col"]: row for row in final_models if row.get("model_path")}
    if not final_meta:
        log("No valid final model paths found. Running benchmark first.")
        result = benchmark()
        return result["forecast_df"]

    forecast_df = forecast_latest(bundle["engineered"], final_meta)
    forecast_df.to_csv(pred_dir / "final_forecast.csv", index=False)
    forecast_df.to_csv(pred_dir / "final_predictions.csv", index=False)
    _save_json({"generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "records": forecast_df.to_dict(orient="records")}, pred_dir / "final_forecast.json")
    if not forecast_df.empty and "target_key" in forecast_df.columns:
        ice_df = forecast_df[forecast_df["target_key"].astype(str).str.startswith("ice")].copy()
        if not ice_df.empty:
            ice_df["risk_probability"] = ice_df["prediction"]
            ice_df.to_csv(pred_dir / "ice_predictions.csv", index=False)
        else:
            pd.DataFrame(columns=["entity_id", "city_name", "horizon_hours", "risk_probability", "recommended_threshold", "risk_class"]).to_csv(pred_dir / "ice_predictions.csv", index=False)
    else:
        pd.DataFrame(columns=["entity_id", "city_name", "horizon_hours", "risk_probability", "recommended_threshold", "risk_class"]).to_csv(pred_dir / "ice_predictions.csv", index=False)
    holdout_results = pd.read_csv(metrics_dir / "holdout_metrics.csv") if (metrics_dir / "holdout_metrics.csv").exists() else pd.DataFrame()
    build_frontend_payloads(forecast_df, holdout_results, meta.get("mode", _choose_mode(bundle["engineered"])), bundle["data"], meta.get("winners", {}), {"feature_columns": list(bundle["engineered"].columns)})
    return forecast_df


def main():
    return run_all()


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Weather + Ice Colab Pipeline")
    parser.add_argument("command", nargs="?", default="all", choices=["setup_data", "build_dataset", "benchmark", "forecast", "all"])
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()
    if args.skip_install:
        CONFIG["run_install"] = False
    if args.command != "all" and CONFIG.get("run_install", True) and not args.skip_install:
        install_requirements()
    if args.command == "setup_data":
        setup_data()
    elif args.command == "build_dataset":
        build_dataset()
    elif args.command == "benchmark":
        benchmark()
    elif args.command == "forecast":
        forecast()
    else:
        run_all()


if __name__ == "__main__":
    _cli()
