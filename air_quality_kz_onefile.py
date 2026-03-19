from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1) Imports + optional auto-install dependencies
# =============================================================================

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "requests": "requests",
    "matplotlib": "matplotlib",
    "sklearn": "scikit-learn",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "joblib": "joblib",
    "pyarrow": "pyarrow",
}


def _install_if_missing(import_name: str, pip_name: str) -> None:
    if importlib.util.find_spec(import_name) is not None:
        return
    print(f"[bootstrap] installing {pip_name}", file=sys.stderr)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pip_name])


for _imp, _pip in REQUIRED_PACKAGES.items():
    _install_if_missing(_imp, _pip)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

try:
    from catboost import CatBoostRegressor  # type: ignore  # noqa: E402
    CATBOOST_AVAILABLE = True
except Exception:
    CatBoostRegressor = None  # type: ignore
    CATBOOST_AVAILABLE = False

try:
    import xgboost as xgb  # type: ignore  # noqa: E402
    XGBOOST_AVAILABLE = True
except Exception:
    xgb = None  # type: ignore
    XGBOOST_AVAILABLE = False

try:
    import shap  # type: ignore  # noqa: E402
    SHAP_AVAILABLE = True
except Exception:
    shap = None  # type: ignore
    SHAP_AVAILABLE = False

try:
    from neuralforecast import NeuralForecast  # type: ignore  # noqa: E402
    from neuralforecast.models import NHITS  # type: ignore  # noqa: E402
    NEURALFORECAST_AVAILABLE = True
except Exception:
    NeuralForecast = None  # type: ignore
    NHITS = None  # type: ignore
    NEURALFORECAST_AVAILABLE = False


# =============================================================================
# 2) Config / logging
# =============================================================================


def setup_logging(verbose: bool = True) -> logging.Logger:
    logger = logging.getLogger("air_quality_kz")
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setLevel(logging.DEBUG if verbose else logging.INFO)
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(h)
    logger.propagate = False
    return logger


LOGGER = setup_logging(True)


@dataclass
class Config:
    mode: str = "auto_download"
    task: str = "train"
    input_ground: Optional[str] = None
    model_path: Optional[str] = None
    target: str = "both"
    horizons: List[int] = field(default_factory=lambda: [6, 12, 24, 48])
    cities: Optional[List[str]] = None
    station_ids: Optional[List[str]] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    use_archived_forecast_features: bool = False
    enable_lasso: bool = False
    enable_xgboost: bool = False
    enable_nhits: bool = False
    enable_chronos: bool = False
    max_runtime_minutes: float = 35.0
    max_nhits_runtime_minutes: float = 8.0
    top_stations_count: int = 10
    warmup_days: int = 180
    val_window_days: int = 28
    step_days: int = 28
    folds: int = 4
    min_history_days: int = 180
    max_missing_ratio: float = 0.40
    min_valid_pm25_points: int = 500
    min_valid_pm10_points: int = 500
    random_seed: int = 42
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    weather_batch_size: int = 8
    aq_batch_size: int = 8
    verbose: bool = True

    def ensure_dirs(self) -> None:
        for p in [
            self.artifacts_dir,
            self.artifacts_dir / "metrics",
            self.artifacts_dir / "plots",
            self.artifacts_dir / "models",
            self.artifacts_dir / "reports",
            self.artifacts_dir / "predictions",
        ]:
            p.mkdir(parents=True, exist_ok=True)

    @property
    def processed_dataset_path(self) -> Path:
        return self.artifacts_dir / "processed_dataset.parquet"

    @property
    def station_summary_path(self) -> Path:
        return self.artifacts_dir / "station_summary.csv"

    @property
    def leaderboard_path(self) -> Path:
        return self.artifacts_dir / "metrics" / "leaderboard.csv"

    @property
    def fold_metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics" / "fold_metrics.csv"

    @property
    def oof_predictions_path(self) -> Path:
        return self.artifacts_dir / "predictions" / "oof_predictions.csv"

    @property
    def report_path(self) -> Path:
        return self.artifacts_dir / "reports" / "report.md"

    @property
    def best_model_path(self) -> Path:
        return self.artifacts_dir / "models" / "best_model.joblib"

    @property
    def model_sweep_full_path(self) -> Path:
        return self.artifacts_dir / "metrics" / "model_sweep_full.csv"

    @property
    def model_sweep_summary_path(self) -> Path:
        return self.artifacts_dir / "metrics" / "model_sweep_summary.csv"

    @property
    def model_sweep_by_regime_path(self) -> Path:
        return self.artifacts_dir / "metrics" / "model_sweep_by_regime.csv"

    @property
    def best_non_baseline_path(self) -> Path:
        return self.artifacts_dir / "metrics" / "best_non_baseline.csv"

    @property
    def model_sweep_report_path(self) -> Path:
        return self.artifacts_dir / "reports" / "model_sweep_report.md"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    try:
        import random

        random.seed(seed)
    except Exception:
        pass


@dataclass
class ProgressTracker:
    total_tasks: int = 0
    completed_tasks: int = 0
    started_at: float = field(default_factory=time.time)

    def start(self, total_tasks: int) -> None:
        self.total_tasks = max(1, int(total_tasks))
        self.completed_tasks = 0
        self.started_at = time.time()

    def elapsed_seconds(self) -> int:
        return int(time.time() - self.started_at)

    def avg_seconds_per_task(self) -> float:
        if self.completed_tasks <= 0:
            return 0.0
        return (time.time() - self.started_at) / float(self.completed_tasks)

    def estimated_remaining_seconds(self) -> int:
        if self.completed_tasks <= 0:
            return 0
        remaining = max(0, self.total_tasks - self.completed_tasks)
        return int(round(remaining * self.avg_seconds_per_task()))

    def tick(self, regime: str, fold: str, target: str, model: str) -> None:
        self.completed_tasks += 1
        LOGGER.info(
            f"[progress] step {self.completed_tasks}/{self.total_tasks} | "
            f"elapsed={self.elapsed_seconds()}s | eta={self.estimated_remaining_seconds()}s | "
            f"regime={regime} | fold={fold} | target={target} | model={model}"
        )


PROGRESS = ProgressTracker()


# =============================================================================
# 3) Utility functions + schema normalization
# =============================================================================


def parse_date(value: Optional[str]) -> Optional[pd.Timestamp]:
    if value in (None, ""):
        return None
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Could not parse date: {value}")
    return ts


def safe_read_file(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    return pd.read_csv(p)


def as_list(v: Optional[Sequence[str] | str]) -> Optional[List[str]]:
    if v is None:
        return None
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    return list(v)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    m = denom != 0
    if not m.any():
        return np.nan
    return float(np.mean(2.0 * np.abs(y_pred[m] - y_true[m]) / denom[m]) * 100.0)


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.allclose(y_true, y_true[0]):
        return np.nan
    return float(r2_score(y_true, y_pred))


def season_from_month(month: int) -> int:
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def heating_season(month: int) -> int:
    return int(month in (10, 11, 12, 1, 2, 3, 4))


def normalize_bool_like_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    out = pd.Series(np.nan, index=s.index, dtype="float")
    mask = s.notna()
    if mask.any():
        out.loc[mask] = (
            s.loc[mask]
            .astype(str)
            .str.lower()
            .isin({"1", "true", "t", "yes", "y", "automatic", "auto"})
            .astype(int)
        )
    return out


COLUMN_SYNONYMS = {
    "timestamp": ["timestamp", "datetime", "date", "time", "obs_time", "measurement_time"],
    "station_id": ["station_id", "stationid", "site_id", "siteid", "station", "id"],
    "station_name": ["station_name", "name", "site_name"],
    "city": ["city", "town", "settlement"],
    "lat": ["lat", "latitude", "y"],
    "lon": ["lon", "lng", "long", "longitude", "x"],
    "pm25": ["pm25", "pm2_5", "pm2.5", "pm_25", "pm2p5", "pm25ugm3"],
    "pm10": ["pm10", "pm_10", "pm10ugm3"],
    "no2": ["no2", "nitrogen_dioxide"],
    "no": ["no", "nitric_oxide"],
    "co": ["co", "carbon_monoxide"],
    "so2": ["so2", "sulphur_dioxide", "sulfur_dioxide"],
    "o3": ["o3", "ozone"],
    "wd": ["wd", "wind_direction", "wind_dir", "wdir"],
    "ws": ["ws", "wind_speed", "windspeed", "wind"],
    "bp": ["bp", "pressure", "surface_pressure", "air_pressure"],
    "at": ["at", "temperature", "temp", "air_temperature", "temperature_2m"],
    "humidity": ["humidity", "rh", "relative_humidity", "relative_humidity_2m"],
    "precipitation": ["precipitation", "precip", "rain", "rainfall"],
    "cloud_cover": ["cloud_cover", "cloudcover"],
    "station_type": ["station_type", "type", "post_type"],
    "is_automatic": ["is_automatic", "automatic", "auto", "station_automatic"],
    "elevation": ["elevation", "altitude", "height"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    lower_map = {c.lower().strip(): c for c in df.columns}
    for canonical, aliases in COLUMN_SYNONYMS.items():
        for alias in aliases:
            if alias in lower_map:
                rename_map[lower_map[alias]] = canonical
                break
    return df.rename(columns=rename_map)


def coerce_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df.copy())
    if "timestamp" not in df.columns:
        raise ValueError("timestamp column not found")
    for c in ["lat", "lon", "pm25", "pm10", "no2", "no", "co", "so2", "o3", "wd", "ws", "bp", "at", "humidity", "precipitation", "cloud_cover", "elevation"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "station_id" not in df.columns:
        df["station_id"] = df["station_name"].astype(str) if "station_name" in df.columns else "station_0"
    df["station_id"] = df["station_id"].astype(str)
    if "city" not in df.columns:
        df["city"] = "unknown"
    else:
        df["city"] = df["city"].astype(str)
    if "station_name" not in df.columns:
        df["station_name"] = df["station_id"]
    if "station_type" not in df.columns:
        df["station_type"] = "unknown"
    if "is_automatic" in df.columns:
        df["is_automatic"] = normalize_bool_like_series(df["is_automatic"])
    else:
        df["is_automatic"] = np.nan
    return df


REQUIRED_USER_CSV_COLUMNS = ["timestamp", "station_id", "city", "lat", "lon", "pm25", "pm10"]
OPTIONAL_USER_CSV_COLUMNS = ["no2", "no", "co", "so2", "o3", "wd", "ws", "bp", "at", "is_automatic", "station_name", "station_type"]


def validate_user_ground_truth_csv(df: pd.DataFrame, input_path: str) -> pd.DataFrame:
    normalized = coerce_schema(df)
    present = [c for c in REQUIRED_USER_CSV_COLUMNS if c in normalized.columns]
    missing = [c for c in REQUIRED_USER_CSV_COLUMNS if c not in normalized.columns]
    optional_present = [c for c in OPTIONAL_USER_CSV_COLUMNS if c in normalized.columns]
    optional_missing = [c for c in OPTIONAL_USER_CSV_COLUMNS if c not in normalized.columns]
    ts = pd.to_datetime(normalized["timestamp"], utc=True, errors="coerce") if "timestamp" in normalized.columns else pd.Series(dtype="datetime64[ns, UTC]")
    station_count = int(normalized["station_id"].astype(str).nunique()) if "station_id" in normalized.columns else 0
    LOGGER.info(f"CSV schema check for {input_path}")
    LOGGER.info(f"Required present: {present}")
    LOGGER.info(f"Required missing: {missing}")
    LOGGER.info(f"Optional present: {optional_present}")
    LOGGER.info(f"Optional missing: {optional_missing}")
    LOGGER.info(
        f"CSV stats | rows={len(normalized):,} | stations={station_count:,} | "
        f"date_range={str(ts.min()) if not ts.empty else None} .. {str(ts.max()) if not ts.empty else None}"
    )
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    return normalized


def maybe_soften_thresholds_for_small_dataset(cfg: Config, df: pd.DataFrame) -> Config:
    out = Config(**{**cfg.__dict__})
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if ts.dropna().empty:
        return out
    span_days = float((ts.max() - ts.min()).total_seconds() / 86400.0)
    station_count = int(df["station_id"].astype(str).nunique()) if "station_id" in df.columns else 0
    row_count = int(len(df))
    is_small = span_days < 120 or station_count < 10 or row_count < 50000
    if not is_small:
        LOGGER.info("Dataset is large enough; keeping requested CV/data sufficiency thresholds.")
        return out
    out.folds = min(cfg.folds, 3)
    out.warmup_days = min(cfg.warmup_days, 30 if span_days < 90 else 60)
    out.val_window_days = 14
    out.step_days = 14
    out.min_history_days = min(cfg.min_history_days, 14 if span_days < 45 else 30)
    softened_points = 80 if span_days < 45 or station_count < 4 else 150
    out.min_valid_pm25_points = min(cfg.min_valid_pm25_points, softened_points)
    out.min_valid_pm10_points = min(cfg.min_valid_pm10_points, softened_points)
    LOGGER.info(
        "Small-dataset mode enabled | "
        f"span_days={span_days:.1f} | stations={station_count} | rows={row_count:,} | "
        f"folds={out.folds} | warmup_days={out.warmup_days} | val_window_days={out.val_window_days} | "
        f"step_days={out.step_days} | min_history_days={out.min_history_days} | "
        f"min_valid_pm25_points={out.min_valid_pm25_points} | min_valid_pm10_points={out.min_valid_pm10_points}"
    )
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["hour"] = ts.dt.hour.astype("Int64")
    df["day_of_week"] = ts.dt.dayofweek.astype("Int64")
    df["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)
    df["month"] = ts.dt.month.astype("Int64")
    df["season"] = ts.dt.month.map(lambda x: season_from_month(int(x)) if pd.notna(x) else np.nan).astype("Int64")
    df["heating_season"] = ts.dt.month.map(lambda x: heating_season(int(x)) if pd.notna(x) else np.nan).astype("Int64")
    return df


def safe_haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


# =============================================================================
# 4) Data source adapters
# =============================================================================


@dataclass
class DownloadResult:
    data: Optional[pd.DataFrame]
    source_name: str
    success: bool
    message: str


@dataclass
class SourceAudit:
    sources_used: List[str] = field(default_factory=list)
    source_messages: List[str] = field(default_factory=list)
    failed_sources: List[str] = field(default_factory=list)
    date_min: Optional[str] = None
    date_max: Optional[str] = None
    station_count: int = 0
    automatic_station_count: int = 0
    manual_station_count: int = 0


def _parse_json_payload(payload: Any) -> pd.DataFrame:
    if isinstance(payload, list):
        return pd.DataFrame(payload)
    if isinstance(payload, dict):
        for key in ["data", "results", "result", "items", "records"]:
            if key in payload and isinstance(payload[key], list):
                return pd.DataFrame(payload[key])
        return pd.DataFrame([payload])
    raise ValueError("Unsupported JSON payload format")


def fetch_official_egov_ground_truth(
    cfg: Config,
    start_date: Optional[pd.Timestamp],
    end_date: Optional[pd.Timestamp],
    cities: Optional[List[str]],
    station_ids: Optional[List[str]],
) -> DownloadResult:
    api_key = os.environ.get("EGOV_API_KEY")
    endpoint = os.environ.get("EGOV_GROUND_TRUTH_ENDPOINT") or os.environ.get("EGOV_API_ENDPOINT")
    if not api_key or not endpoint:
        return DownloadResult(None, "egov", False, "EGOV API key or endpoint not set")
    params: Dict[str, Any] = {}
    if start_date is not None:
        params["start_date"] = start_date.strftime("%Y-%m-%d")
    if end_date is not None:
        params["end_date"] = end_date.strftime("%Y-%m-%d")
    if cities:
        params["cities"] = ",".join(cities)
    if station_ids:
        params["station_ids"] = ",".join(station_ids)
    headers = {"Authorization": f"Bearer {api_key}", "x-api-key": api_key, "Accept": "application/json,text/csv,*/*"}
    try:
        resp = requests.get(endpoint, params=params, headers=headers, timeout=90)
        resp.raise_for_status()
        ct = resp.headers.get("content-type", "").lower()
        if "json" in ct:
            df = _parse_json_payload(resp.json())
        else:
            from io import StringIO

            df = pd.read_csv(StringIO(resp.text))
        df = coerce_schema(df)
        return DownloadResult(df, "egov", True, f"Downloaded {len(df):,} rows from official source")
    except Exception as exc:
        return DownloadResult(None, "egov", False, f"Official source failed: {exc}")


def _bigquery_available() -> bool:
    return importlib.util.find_spec("google.cloud.bigquery") is not None


def fetch_airdata_bigquery(
    cfg: Config,
    start_date: Optional[pd.Timestamp],
    end_date: Optional[pd.Timestamp],
    cities: Optional[List[str]],
    station_ids: Optional[List[str]],
) -> DownloadResult:
    if not _bigquery_available():
        return DownloadResult(None, "airdatakz_bigquery", False, "google-cloud-bigquery not installed")
    try:
        from google.cloud import bigquery  # type: ignore
    except Exception as exc:
        return DownloadResult(None, "airdatakz_bigquery", False, f"BigQuery import failed: {exc}")
    try:
        client = bigquery.Client(project="airdatakz-v4")
        table_id = "airdatakz-v4.public.raw_data"
        sensor_table_id = "airdatakz-v4.public.sensors_en"
        table = client.get_table(table_id)
        cols = [f.name for f in table.schema]
        ts_col = next((c for c in cols if c.lower() in {"timestamp", "time", "datetime", "date"}), None)
        station_col = next((c for c in cols if c.lower() in {"station_id", "station", "site_id", "id"}), None)
        select_cols = cols if len(cols) <= 100 else [c for c in [ts_col, station_col, "city", "lat", "lon", "pm25", "pm10"] if c is not None]
        filters = []
        if ts_col and start_date is not None:
            filters.append(f"{ts_col} >= TIMESTAMP('{start_date.strftime('%Y-%m-%d %H:%M:%S')}')")
        if ts_col and end_date is not None:
            filters.append(f"{ts_col} < TIMESTAMP('{(end_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S')}')")
        if station_col and station_ids:
            stations = ",".join([f"'{s}'" for s in station_ids])
            filters.append(f"CAST({station_col} AS STRING) IN ({stations})")
        if "city" in cols and cities:
            cities_q = ",".join([f"'{s}'" for s in cities])
            filters.append(f"CAST(city AS STRING) IN ({cities_q})")
        where = " WHERE " + " AND ".join(filters) if filters else ""
        query = f"SELECT {', '.join(select_cols)} FROM `{table_id}`{where}"
        df = client.query(query).to_dataframe()
        if df.empty:
            return DownloadResult(None, "airdatakz_bigquery", False, "BigQuery returned no rows")
        try:
            sensor_table = client.get_table(sensor_table_id)
            sensor_cols = [f.name for f in sensor_table.schema]
            sensor_station_col = next((c for c in sensor_cols if c.lower() in {"station_id", "station", "site_id", "id"}), None)
            if sensor_station_col:
                sensor_query = f"SELECT * FROM `{sensor_table_id}`"
                sensors = client.query(sensor_query).to_dataframe()
                if not sensors.empty:
                    sensors = coerce_schema(sensors)
                    if sensor_station_col in sensors.columns:
                        sensors = sensors.rename(columns={sensor_station_col: "station_id"})
                    if "station_id" in sensors.columns and "station_id" in df.columns:
                        df = df.merge(sensors.drop_duplicates("station_id"), on="station_id", how="left", suffixes=("", "_sensor"))
        except Exception as exc:
            LOGGER.info(f"BigQuery sensors_en enrichment skipped: {exc}")
        df = coerce_schema(df)
        return DownloadResult(df, "airdatakz_bigquery", True, f"Downloaded {len(df):,} rows from BigQuery")
    except Exception as exc:
        return DownloadResult(None, "airdatakz_bigquery", False, f"BigQuery fallback failed: {exc}")


def _open_meteo_batch(
    url: str,
    latitudes: Sequence[float],
    longitudes: Sequence[float],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    hourly_vars: Sequence[str],
) -> pd.DataFrame:
    params = {
        "latitude": ",".join([f"{x:.6f}" for x in latitudes]),
        "longitude": ",".join([f"{x:.6f}" for x in longitudes]),
        "hourly": ",".join(hourly_vars),
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "timezone": "UTC",
    }
    resp = requests.get(url, params=params, timeout=120)
    resp.raise_for_status()
    payload = resp.json()
    items = payload if isinstance(payload, list) else [payload]
    frames = []
    for item in items:
        hourly = item.get("hourly", {}) if isinstance(item, dict) else {}
        frame = pd.DataFrame(hourly)
        if frame.empty:
            continue
        frame = frame.rename(columns={"time": "timestamp"})
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        frame["lat"] = item.get("latitude")
        frame["lon"] = item.get("longitude")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_open_meteo_weather(stations: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp, cfg: Config, use_historical_forecast: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    if stations.empty or "lat" not in stations.columns or "lon" not in stations.columns:
        return pd.DataFrame(), ["No station coordinates for weather download"]
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast" if use_historical_forecast else "https://archive-api.open-meteo.com/v1/archive"
    hourly_vars = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure", "cloud_cover", "wind_speed_10m", "wind_direction_10m"]
    uniq = stations[["station_id", "lat", "lon"]].dropna().drop_duplicates()
    logs: List[str] = []
    frames: List[pd.DataFrame] = []
    for i in range(0, len(uniq), max(1, cfg.weather_batch_size)):
        batch = uniq.iloc[i : i + cfg.weather_batch_size]
        try:
            frame = _open_meteo_batch(url, batch["lat"].tolist(), batch["lon"].tolist(), start_date, end_date, hourly_vars)
            if frame.empty:
                logs.append(f"weather batch {i} returned no rows")
                continue
            frame = frame.rename(columns={
                "temperature_2m": "temperature",
                "relative_humidity_2m": "humidity",
                "surface_pressure": "pressure",
                "wind_speed_10m": "wind_speed",
                "wind_direction_10m": "wind_direction",
            })
            merged = frame.merge(batch, on=["lat", "lon"], how="left")
            frames.append(merged)
            logs.append(f"downloaded weather for {len(batch)} stations")
        except Exception as exc:
            logs.append(f"weather batch failed: {exc}")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), logs


def fetch_open_meteo_air_quality(stations: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp, cfg: Config) -> Tuple[pd.DataFrame, List[str]]:
    if stations.empty or "lat" not in stations.columns or "lon" not in stations.columns:
        return pd.DataFrame(), ["No station coordinates for AQ download"]
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    hourly_vars = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "aerosol_optical_depth", "dust"]
    uniq = stations[["station_id", "lat", "lon"]].dropna().drop_duplicates()
    logs: List[str] = []
    frames: List[pd.DataFrame] = []
    for i in range(0, len(uniq), max(1, cfg.aq_batch_size)):
        batch = uniq.iloc[i : i + cfg.aq_batch_size]
        try:
            frame = _open_meteo_batch(url, batch["lat"].tolist(), batch["lon"].tolist(), start_date, end_date, hourly_vars)
            if frame.empty:
                logs.append(f"aq batch {i} returned no rows")
                continue
            frame = frame.rename(columns={
                "pm2_5": "ext_pm25",
                "pm10": "ext_pm10",
                "nitrogen_dioxide": "ext_no2",
                "ozone": "ext_o3",
                "aerosol_optical_depth": "ext_aod",
                "dust": "ext_dust",
            })
            merged = frame.merge(batch, on=["lat", "lon"], how="left")
            frames.append(merged)
            logs.append(f"downloaded aq for {len(batch)} stations")
        except Exception as exc:
            logs.append(f"aq batch failed: {exc}")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), logs


def fetch_almaty_air_initiative(stations: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp, cfg: Config) -> Tuple[pd.DataFrame, List[str]]:
    api_key = os.environ.get("AAI_API_KEY")
    endpoint = os.environ.get("AAI_ENDPOINT") or os.environ.get("AAI_API_ENDPOINT")
    if not api_key or not endpoint:
        return pd.DataFrame(), ["AAI skipped: key or endpoint not set"]
    try:
        headers = {"Authorization": f"Bearer {api_key}", "x-api-key": api_key}
        resp = requests.get(endpoint, params={"start_date": start_date.strftime("%Y-%m-%d"), "end_date": end_date.strftime("%Y-%m-%d")}, headers=headers, timeout=120)
        resp.raise_for_status()
        if "json" in resp.headers.get("content-type", "").lower():
            df = _parse_json_payload(resp.json())
        else:
            from io import StringIO
            df = pd.read_csv(StringIO(resp.text))
        return coerce_schema(df), [f"AAI downloaded {len(df):,} rows"]
    except Exception as exc:
        return pd.DataFrame(), [f"AAI skipped: {exc}"]


# =============================================================================
# 5) Loading / cleaning / preprocessing
# =============================================================================


def load_ground_truth(cfg: Config) -> Tuple[pd.DataFrame, SourceAudit]:
    audit = SourceAudit()
    start_ts = parse_date(cfg.start_date)
    end_ts = parse_date(cfg.end_date)
    if cfg.mode == "user_csv":
        if not cfg.input_ground:
            raise ValueError("--input-ground required for user_csv")
        df = validate_user_ground_truth_csv(safe_read_file(cfg.input_ground), cfg.input_ground)
        audit.sources_used.append("user_csv")
        audit.source_messages.append(f"Loaded user file {cfg.input_ground}")
        return df, audit
    if cfg.mode == "hybrid" and cfg.input_ground:
        df = validate_user_ground_truth_csv(safe_read_file(cfg.input_ground), cfg.input_ground)
        audit.sources_used.append("user_csv")
        audit.source_messages.append(f"Loaded hybrid ground truth file {cfg.input_ground}")
        return df, audit
    egov = fetch_official_egov_ground_truth(cfg, start_ts, end_ts, cfg.cities, cfg.station_ids)
    if egov.success and egov.data is not None and not egov.data.empty:
        audit.sources_used.append("egov")
        audit.source_messages.append(egov.message)
        return egov.data, audit
    audit.failed_sources.append(egov.message)
    bq = fetch_airdata_bigquery(cfg, start_ts, end_ts, cfg.cities, cfg.station_ids)
    if bq.success and bq.data is not None and not bq.data.empty:
        audit.sources_used.append("airdatakz_bigquery")
        audit.source_messages.append(bq.message)
        return bq.data, audit
    audit.failed_sources.append(bq.message)
    raise RuntimeError("Ground truth could not be loaded; provide --input-ground or configure EGOV/BigQuery access")


def filter_and_align_ground_truth(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = coerce_schema(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    if cfg.start_date:
        df = df[df["timestamp"] >= parse_date(cfg.start_date)]
    if cfg.end_date:
        df = df[df["timestamp"] <= parse_date(cfg.end_date) + pd.Timedelta(days=1)]
    if cfg.cities:
        df = df[df["city"].astype(str).isin(set(cfg.cities))]
    if cfg.station_ids:
        df = df[df["station_id"].astype(str).isin(set(cfg.station_ids))]
    if "is_automatic" in df.columns and df["is_automatic"].notna().any():
        df = df[df["is_automatic"].fillna(0).astype(int) == 1]
    else:
        LOGGER.warning("automatic/manual station flag is missing or incomplete")
    df = df.sort_values(["station_id", "timestamp"]).drop_duplicates(["station_id", "timestamp"], keep="last")
    return df.reset_index(drop=True)


def build_hourly_station_grid(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    frames = []
    for sid, g in df.groupby("station_id", sort=False):
        g = g.sort_values("timestamp").copy()
        idx = pd.date_range(g["timestamp"].min().floor("h"), g["timestamp"].max().ceil("h"), freq="h", tz="UTC")
        g = g.set_index("timestamp").reindex(idx)
        g.index.name = "timestamp"
        g["station_id"] = sid
        for c in ["city", "lat", "lon", "station_name", "station_type", "is_automatic", "elevation"]:
            if c in g.columns:
                g[c] = g[c].ffill().bfill()
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)


def attach_covariates(base: pd.DataFrame, weather_df: pd.DataFrame, aq_df: pd.DataFrame, aai_df: pd.DataFrame) -> pd.DataFrame:
    df = base.copy()
    for cov in [weather_df, aq_df, aai_df]:
        if cov is None or cov.empty:
            continue
        cov = coerce_schema(cov)
        cov["timestamp"] = pd.to_datetime(cov["timestamp"], utc=True, errors="coerce")
        if "station_id" not in cov.columns:
            if "lat" in cov.columns and "lon" in cov.columns and "lat" in df.columns and "lon" in df.columns:
                cov = cov.merge(df[["station_id", "lat", "lon"]].drop_duplicates(), on=["lat", "lon"], how="left")
        if "station_id" not in cov.columns:
            continue
        keep_cols = [c for c in cov.columns if c not in {"city", "station_name", "station_type"}]
        df = df.merge(cov[keep_cols], on=["timestamp", "station_id"], how="left", suffixes=("", "_cov"))
    return df


def generate_station_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("station_id"):
        g = g.sort_values("timestamp")
        span_days = (g["timestamp"].max() - g["timestamp"].min()).total_seconds() / 86400.0 if len(g) else 0.0
        rows.append({
            "station_id": sid,
            "city": g["city"].mode().iloc[0] if "city" in g.columns and not g["city"].mode().empty else "unknown",
            "station_name": g["station_name"].mode().iloc[0] if "station_name" in g.columns and not g["station_name"].mode().empty else sid,
            "station_type": g["station_type"].mode().iloc[0] if "station_type" in g.columns and not g["station_type"].mode().empty else "unknown",
            "is_automatic": int(g["is_automatic"].dropna().mode().iloc[0]) if "is_automatic" in g.columns and not g["is_automatic"].dropna().empty else np.nan,
            "lat": g["lat"].dropna().iloc[0] if "lat" in g.columns and g["lat"].notna().any() else np.nan,
            "lon": g["lon"].dropna().iloc[0] if "lon" in g.columns and g["lon"].notna().any() else np.nan,
            "elevation": g["elevation"].dropna().iloc[0] if "elevation" in g.columns and g["elevation"].notna().any() else np.nan,
            "n_rows": len(g),
            "span_days": span_days,
            "pm25_valid": int(g["pm25"].notna().sum()) if "pm25" in g.columns else 0,
            "pm10_valid": int(g["pm10"].notna().sum()) if "pm10" in g.columns else 0,
            "missing_ratio": float(g[["pm25", "pm10"]].isna().mean().mean()) if {"pm25", "pm10"}.issubset(g.columns) else np.nan,
        })
    return pd.DataFrame(rows)


def filter_stations_by_sufficiency(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary = generate_station_summary(df)
    if summary.empty:
        return df.iloc[0:0].copy(), summary
    keep = summary["span_days"] >= cfg.min_history_days
    keep &= summary["missing_ratio"].fillna(1.0) <= cfg.max_missing_ratio
    pollutant_keep = (summary["pm25_valid"] >= cfg.min_valid_pm25_points) | (summary["pm10_valid"] >= cfg.min_valid_pm10_points)
    keep &= pollutant_keep
    keep_ids = set(summary.loc[keep, "station_id"].astype(str))
    return df[df["station_id"].astype(str).isin(keep_ids)].reset_index(drop=True), summary.sort_values(["span_days", "n_rows"], ascending=False)


def preprocess_and_merge(
    ground: pd.DataFrame,
    cfg: Config,
    weather_df: pd.DataFrame = pd.DataFrame(),
    aq_df: pd.DataFrame = pd.DataFrame(),
    aai_df: pd.DataFrame = pd.DataFrame(),
) -> Tuple[pd.DataFrame, pd.DataFrame, SourceAudit]:
    audit = SourceAudit()
    df = filter_and_align_ground_truth(ground, cfg)
    audit.station_count = int(df["station_id"].nunique())
    audit.date_min = str(df["timestamp"].min()) if not df.empty else None
    audit.date_max = str(df["timestamp"].max()) if not df.empty else None
    if "is_automatic" in df.columns and df["is_automatic"].notna().any():
        audit.automatic_station_count = int(df.groupby("station_id")["is_automatic"].max().fillna(0).eq(1).sum())
    audit.manual_station_count = max(0, audit.station_count - audit.automatic_station_count)
    df = build_hourly_station_grid(df)
    df = attach_covariates(df, weather_df, aq_df, aai_df)
    df = add_time_features(df)
    for sid, idx in df.groupby("station_id").groups.items():
        g = df.loc[idx].sort_values("timestamp").copy()
        for c in ["temperature", "humidity", "precipitation", "pressure", "cloud_cover", "wind_speed", "wind_direction", "ext_pm25", "ext_pm10", "ext_no2", "ext_o3", "ext_aod", "ext_dust", "no2", "no", "co", "so2", "o3"]:
            if c in g.columns:
                g[c] = g[c].interpolate(limit=2, limit_direction="both").ffill(limit=2).bfill(limit=2)
        df.loc[g.index, g.columns] = g.values
    summary = generate_station_summary(df)
    df, summary = filter_stations_by_sufficiency(df, cfg)
    return df.reset_index(drop=True), summary, audit


# =============================================================================
# 6) Feature engineering + targets
# =============================================================================


LAG_SPECS = {
    "pm25": [1, 2, 3, 6, 12, 24, 48, 72, 168],
    "pm10": [1, 2, 3, 6, 12, 24, 48, 72, 168],
    "no2": [1, 6, 24],
    "no": [1, 6, 24],
    "co": [1, 6, 24],
    "so2": [1, 6, 24],
    "o3": [1, 6, 24],
}

ROLL_WINDOWS = [3, 6, 12, 24, 48, 72, 168]


def _station_transform(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("timestamp").copy()
    for base in ["pm25", "pm10"]:
        if base in g.columns:
            x = g[base]
            for lag in LAG_SPECS[base]:
                g[f"{base}_lag_{lag}"] = x.shift(lag)
            shifted = x.shift(1)
            for win in ROLL_WINDOWS:
                g[f"{base}_rolling_mean_{win}"] = shifted.rolling(win, min_periods=1).mean()
                g[f"{base}_rolling_std_{win}"] = shifted.rolling(win, min_periods=2).std()
            g[f"{base}_rolling_min_24"] = shifted.rolling(24, min_periods=1).min()
            g[f"{base}_rolling_max_24"] = shifted.rolling(24, min_periods=1).max()
            g[f"{base}_ewm_mean_6"] = shifted.ewm(span=6, adjust=False).mean()
            g[f"{base}_ewm_mean_24"] = shifted.ewm(span=24, adjust=False).mean()
            g[f"{base}_delta_1"] = x.diff(1)
            g[f"{base}_delta_3"] = x.diff(3)
            g[f"{base}_delta_24"] = x.diff(24)
            g[f"{base}_ratio_to_24h_mean"] = x / g[f"{base}_rolling_mean_24"]
    for base in ["no2", "no", "co", "so2", "o3"]:
        if base in g.columns:
            x = g[base]
            for lag in LAG_SPECS[base]:
                g[f"{base}_lag_{lag}"] = x.shift(lag)
    for c in ["pm25", "pm10", "temperature", "humidity", "pressure", "wind_speed", "ext_pm25", "ext_pm10"]:
        if c in g.columns:
            g[f"is_missing_{c}"] = g[c].isna().astype(int)
            last_valid = g["timestamp"].where(g[c].notna()).ffill()
            g[f"age_since_last_valid_{c}"] = (g["timestamp"] - last_valid).dt.total_seconds() / 3600.0
            gap = g[c].isna().astype(int)
            g[f"gap_length_{c}"] = gap.groupby((gap != gap.shift()).cumsum()).cumsum()
    return g


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    frames = [_station_transform(g) for _, g in df.groupby("station_id", sort=False)]
    out = pd.concat(frames, ignore_index=True)
    if "wind_direction" in out.columns:
        r = np.deg2rad(out["wind_direction"].astype(float))
        out["wind_dir_sin"] = np.sin(r)
        out["wind_dir_cos"] = np.cos(r)
    elif "wd" in out.columns:
        r = np.deg2rad(out["wd"].astype(float))
        out["wind_dir_sin"] = np.sin(r)
        out["wind_dir_cos"] = np.cos(r)
    else:
        out["wind_dir_sin"] = np.nan
        out["wind_dir_cos"] = np.nan
    for c in ["temperature", "humidity", "precipitation", "pressure", "cloud_cover", "wind_speed", "wind_direction", "ext_pm25", "ext_pm10", "ext_no2", "ext_o3", "ext_aod", "ext_dust", "elevation"]:
        if c not in out.columns:
            out[c] = np.nan
    for c in ["station_type", "city", "station_name"]:
        if c not in out.columns:
            out[c] = "unknown"
    return out


def generate_targets(df: pd.DataFrame, horizons: Sequence[int]) -> pd.DataFrame:
    out = df.copy()
    for pollutant in ["pm25", "pm10"]:
        if pollutant not in out.columns:
            continue
        for h in horizons:
            out[f"{pollutant}_h{int(h)}"] = out.groupby("station_id")[pollutant].shift(-int(h))
    return out


def maybe_add_risk_flag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "pm25" in out.columns:
        out["pm25_risk_high"] = (out["pm25"] >= 35).astype(float)
    if "pm10" in out.columns:
        out["pm10_risk_high"] = (out["pm10"] >= 50).astype(float)
    return out


# =============================================================================
# 7) Rolling-origin CV + metrics
# =============================================================================


@dataclass
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def rolling_origin_splits(df: pd.DataFrame, cfg: Config) -> List[Fold]:
    idx = pd.Index(sorted(pd.to_datetime(df["timestamp"], utc=True).dropna().unique()))
    if len(idx) == 0:
        return []
    start_ts = idx.min()
    end_ts = idx.max()
    val_start = start_ts + pd.Timedelta(days=cfg.warmup_days)
    folds: List[Fold] = []
    fold_id = 0
    while val_start < end_ts and fold_id < cfg.folds:
        val_end = min(val_start + pd.Timedelta(days=cfg.val_window_days), end_ts + pd.Timedelta(hours=1))
        folds.append(Fold(fold_id=fold_id, train_start=start_ts, train_end=val_start, val_start=val_start, val_end=val_end))
        val_start = val_start + pd.Timedelta(days=cfg.step_days)
        fold_id += 1
    return folds


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if not m.any():
        return {"mae": np.nan, "rmse": np.nan, "smape": np.nan, "r2": np.nan, "n": 0}
    yt = y_true[m].astype(float)
    yp = y_pred[m].astype(float)
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "smape": float(smape(yt, yp)),
        "r2": float(safe_r2(yt, yp)),
        "n": int(m.sum()),
    }


def baseline_predictions(df: pd.DataFrame, pollutant: str, horizon: int) -> pd.Series:
    current = df[pollutant] if pollutant in df.columns else pd.Series(np.nan, index=df.index)
    seasonal = df.get(f"{pollutant}_lag_24", pd.Series(np.nan, index=df.index))
    return seasonal if horizon == 24 else current


BASELINE_MODELS = {"persistence", "seasonal_naive_24", "seasonal_naive_168", "rolling_mean_24", "drift"}


def baseline_prediction_map(df: pd.DataFrame, pollutant: str, horizon: int) -> Dict[str, pd.Series]:
    current = df[pollutant] if pollutant in df.columns else pd.Series(np.nan, index=df.index)
    lag_24 = df.get(f"{pollutant}_lag_24", pd.Series(np.nan, index=df.index))
    lag_168 = df.get(f"{pollutant}_lag_168", pd.Series(np.nan, index=df.index))
    rolling_mean_24 = df.get(f"{pollutant}_rolling_mean_24", pd.Series(np.nan, index=df.index))
    lag_1 = df.get(f"{pollutant}_lag_1", pd.Series(np.nan, index=df.index))
    lag_24_for_drift = df.get(f"{pollutant}_lag_24", pd.Series(np.nan, index=df.index))
    drift = current + (float(horizon) / 24.0) * (lag_1 - lag_24_for_drift)
    return {
        "persistence": current,
        "seasonal_naive_24": lag_24,
        "seasonal_naive_168": lag_168,
        "rolling_mean_24": rolling_mean_24,
        "drift": drift,
    }


def infer_feature_columns(df: pd.DataFrame, target_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    excluded = set(target_cols) | {"timestamp"}
    num_cols, cat_cols = [], []
    for c in df.columns:
        if c in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            num_cols.append(c)
        elif df[c].dtype == object or isinstance(df[c].dtype, pd.CategoricalDtype):
            cat_cols.append(c)
    return num_cols, cat_cols


def metric_frame_from_predictions(pred_df: pd.DataFrame, target_col: str, pred_col: str, model_name: str, fold_id: int, pollutant: str, horizon: int) -> Dict[str, Any]:
    m = regression_metrics(pred_df[target_col].to_numpy(), pred_df[pred_col].to_numpy())
    station_macro_mae = np.nan
    station_macro_rmse = np.nan
    top_decile_mae = np.nan
    winter_mae = np.nan
    if "station_id" in pred_df.columns:
        grouped = pred_df.dropna(subset=[target_col, pred_col]).groupby("station_id")
        if len(grouped) > 0:
            station_macro_mae = float(np.mean([mean_absolute_error(g[target_col], g[pred_col]) for _, g in grouped if len(g) > 0]))
            station_macro_rmse = float(np.mean([np.sqrt(mean_squared_error(g[target_col], g[pred_col])) for _, g in grouped if len(g) > 0]))
    valid = pred_df.dropna(subset=[target_col, pred_col]).copy()
    if not valid.empty:
        threshold = valid[target_col].quantile(0.9)
        top = valid[valid[target_col] >= threshold]
        if not top.empty:
            top_decile_mae = float(mean_absolute_error(top[target_col], top[pred_col]))
        if "timestamp" in valid.columns:
            ts = pd.to_datetime(valid["timestamp"], utc=True, errors="coerce")
            winter = valid[ts.dt.month.isin([12, 1, 2])]
            if len(winter) >= 20:
                winter_mae = float(mean_absolute_error(winter[target_col], winter[pred_col]))
    m.update({"model": model_name, "fold": fold_id, "pollutant": pollutant, "horizon": horizon, "target": target_col})
    m.update({"station_macro_mae": station_macro_mae, "station_macro_rmse": station_macro_rmse, "top_decile_mae": top_decile_mae, "winter_mae": winter_mae})
    return m


# =============================================================================
# 8) Models
# =============================================================================


def build_model(name: str, cfg: Config) -> Any:
    if name == "ridge":
        return Ridge(alpha=1.0, random_state=cfg.random_seed)
    if name == "elastic_net":
        return ElasticNet(alpha=0.0005, l1_ratio=0.2, random_state=cfg.random_seed, max_iter=10000)
    if name == "huber":
        return HuberRegressor(alpha=0.0001, epsilon=1.35, max_iter=300)
    if name == "lasso":
        return Lasso(alpha=0.0005, random_state=cfg.random_seed, max_iter=10000)
    if name == "lightgbm":
        return LGBMRegressor(
            n_estimators=350,
            learning_rate=0.03,
            num_leaves=48,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=cfg.random_seed,
            n_jobs=-1,
            verbosity=-1,
        )
    if name == "catboost" and CATBOOST_AVAILABLE:
        return CatBoostRegressor(
            iterations=400,
            learning_rate=0.03,
            depth=6,
            loss_function="RMSE",
            random_seed=cfg.random_seed,
            verbose=False,
        )
    if name == "xgboost" and XGBOOST_AVAILABLE:
        return xgb.XGBRegressor(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=8,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=cfg.random_seed,
            n_jobs=-1,
        )
    if name == "hist_gbr":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=8, random_state=cfg.random_seed)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=250, max_depth=14, n_jobs=-1, random_state=cfg.random_seed)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=250, max_depth=14, n_jobs=-1, random_state=cfg.random_seed)
    raise ValueError(f"Model unavailable: {name}")


def make_preprocessor(num_cols: List[str], cat_cols: List[str], for_linear: bool) -> ColumnTransformer:
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler() if for_linear else "passthrough")])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OneHotEncoder(handle_unknown="ignore") if for_linear else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)], remainder="drop")


def train_sklearn_style_model(name: str, X_train: pd.DataFrame, y_train: pd.Series, num_cols: List[str], cat_cols: List[str], cfg: Config) -> Pipeline:
    pre = make_preprocessor(num_cols, cat_cols, for_linear=name in {"ridge", "lasso"})
    model = build_model(name, cfg)
    pipe = Pipeline([("preprocess", pre), ("model", model)])
    pipe.fit(X_train, y_train)
    return pipe


def train_model_with_validation(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    num_cols: List[str],
    cat_cols: List[str],
    cfg: Config,
) -> Any:
    pre = make_preprocessor(num_cols, cat_cols, for_linear=name in {"ridge", "lasso", "elastic_net", "huber"})
    Xt = pre.fit_transform(X_train, y_train)
    Xv = pre.transform(X_val)
    model = build_model(name, cfg)
    if name == "lightgbm":
        model.fit(Xt, y_train, eval_set=[(Xv, y_val)], eval_metric="l1", callbacks=[])
    elif name == "catboost" and CATBOOST_AVAILABLE:
        model.fit(Xt, y_train, eval_set=(Xv, y_val), use_best_model=True, early_stopping_rounds=50, verbose=False)
    elif name == "xgboost" and XGBOOST_AVAILABLE:
        model.fit(Xt, y_train, eval_set=[(Xv, y_val)], verbose=False)
    else:
        model.fit(Xt, y_train)
    return {"preprocess": pre, "model": model}


def predict_trained_model(model_bundle: Any, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model_bundle, Pipeline):
        return model_bundle.predict(X)
    if isinstance(model_bundle, dict) and "preprocess" in model_bundle and "model" in model_bundle:
        Xt = model_bundle["preprocess"].transform(X)
        return model_bundle["model"].predict(Xt)
    return model_bundle.predict(X)


def train_nhits_benchmark(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    pollutant: str,
    horizon: int,
    target_col: str,
    cfg: Config,
) -> Optional[np.ndarray]:
    if not NEURALFORECAST_AVAILABLE or horizon not in {24, 48}:
        return None
    try:
        train_nf = train_df[["station_id", "timestamp", target_col]].rename(columns={"station_id": "unique_id", "timestamp": "ds", target_col: "y"}).copy()
        val_nf = val_df[["station_id", "timestamp", target_col]].rename(columns={"station_id": "unique_id", "timestamp": "ds", target_col: "y"}).copy()
        model = NHITS(h=horizon, input_size=max(24, horizon * 2), max_steps=100, random_seed=cfg.random_seed)
        nf = NeuralForecast(models=[model], freq="h")
        nf.fit(train_nf)
        pred = nf.predict(futr_df=val_nf[["unique_id", "ds"]])
        pred_col = [c for c in pred.columns if c not in {"unique_id", "ds"}][0]
        merged = val_nf.merge(pred[["unique_id", "ds", pred_col]], on=["unique_id", "ds"], how="left")
        return merged[pred_col].to_numpy()
    except Exception as exc:
        LOGGER.warning(f"NHITS failed for {target_col}: {exc}")
        return None


def complexity_penalty(model_name: str) -> float:
    return {
        "persistence": 0.0,
        "seasonal_naive_24": 0.0,
        "seasonal_naive_168": 0.0,
        "rolling_mean_24": 0.02,
        "drift": 0.03,
        "ridge": 0.1,
        "elastic_net": 0.12,
        "huber": 0.12,
        "lasso": 0.1,
        "lightgbm": 0.25,
        "catboost": 0.25,
        "xgboost": 0.4,
        "hist_gbr": 0.3,
        "random_forest": 0.45,
        "extra_trees": 0.45,
        "nhits": 0.8,
        "chronos": 0.9,
    }.get(model_name, 0.5)


def aggregate_leaderboard(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        fold_metrics.groupby(["regime", "model", "target", "pollutant", "horizon"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            smape_mean=("smape", "mean"),
            r2_mean=("r2", "mean"),
            station_macro_mae_mean=("station_macro_mae", "mean"),
            station_macro_rmse_mean=("station_macro_rmse", "mean"),
            top_decile_mae_mean=("top_decile_mae", "mean"),
            winter_mae_mean=("winter_mae", "mean"),
            n=("n", "sum"),
        )
        .sort_values(["regime", "target", "horizon", "mae_mean", "rmse_mean"])
    )


def select_winner(leaderboard: pd.DataFrame) -> pd.DataFrame:
    if leaderboard.empty:
        return leaderboard
    if "regime" in leaderboard.columns and leaderboard["regime"].eq("global").any():
        leaderboard = leaderboard[leaderboard["regime"] == "global"].copy()
    rows = []
    for target in leaderboard["target"].dropna().unique():
        sub = leaderboard[leaderboard["target"] == target].copy()
        piv = sub.pivot_table(index="model", columns="horizon", values="mae_mean", aggfunc="mean")
        rank_by_h = piv.rank(axis=0, method="average")
        for model in piv.index:
            vals = piv.loc[model]
            rank_24 = float(rank_by_h.loc[model, 24]) if 24 in rank_by_h.columns and model in rank_by_h.index else np.nan
            rank_48 = float(rank_by_h.loc[model, 48]) if 48 in rank_by_h.columns and model in rank_by_h.index else np.nan
            avg_rank = float(np.nanmean(rank_by_h.loc[model].values))
            variance = float(np.nanstd(vals.values))
            score = 0.35 * rank_24 + 0.35 * rank_48 + 0.20 * avg_rank + 0.08 * variance + 0.02 * complexity_penalty(model)
            rows.append({"target": target, "model": model, "selection_score": score, "mae_24": float(vals.get(24, np.nan)), "mae_48": float(vals.get(48, np.nan))})
    scores = pd.DataFrame(rows)
    if scores.empty:
        return scores
    return scores.groupby("model", as_index=False).agg(selection_score=("selection_score", "mean"), mae_24=("mae_24", "mean"), mae_48=("mae_48", "mean")).sort_values(["selection_score", "mae_24", "mae_48"])


def choose_global_winner(winner_scores: pd.DataFrame) -> str:
    if winner_scores.empty:
        return "lightgbm"
    return str(winner_scores.iloc[0]["model"])


def select_top_station_ids(summary: pd.DataFrame, top_n: int) -> List[str]:
    if summary.empty:
        return []
    ranked = summary.copy()
    ranked["pm_total"] = ranked["pm25_valid"].fillna(0) + ranked["pm10_valid"].fillna(0)
    ranked = ranked.sort_values(["pm_total", "span_days", "n_rows"], ascending=False)
    return ranked.head(top_n)["station_id"].astype(str).tolist()


def get_sweep_horizons(cfg: Config) -> List[int]:
    preferred = [h for h in cfg.horizons if int(h) in {24, 48}]
    return preferred if preferred else list(cfg.horizons)


def get_model_sweep_names(cfg: Config, runtime_minutes: float) -> List[str]:
    names = ["ridge", "elastic_net", "huber", "lightgbm", "catboost", "hist_gbr"]
    if cfg.enable_lasso:
        names.insert(3, "lasso")
    if cfg.enable_xgboost and XGBOOST_AVAILABLE:
        names.append("xgboost")
    if cfg.enable_nhits and NEURALFORECAST_AVAILABLE and runtime_minutes <= cfg.max_nhits_runtime_minutes:
        names.append("nhits")
    if runtime_minutes <= cfg.max_runtime_minutes * 0.6:
        names.extend(["random_forest", "extra_trees"])
    return names


class DirectBaselineModel:
    def __init__(self, pollutant_name: str, horizon_name: int, baseline_kind: str = "persistence"):
        self.pollutant_name = pollutant_name
        self.horizon_name = horizon_name
        self.baseline_kind = baseline_kind

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.baseline_kind == "seasonal_naive_24" and f"{self.pollutant_name}_lag_24" in X.columns:
            return X[f"{self.pollutant_name}_lag_24"].to_numpy()
        if self.baseline_kind == "seasonal_naive_168" and f"{self.pollutant_name}_lag_168" in X.columns:
            return X[f"{self.pollutant_name}_lag_168"].to_numpy()
        if self.baseline_kind == "rolling_mean_24" and f"{self.pollutant_name}_rolling_mean_24" in X.columns:
            return X[f"{self.pollutant_name}_rolling_mean_24"].to_numpy()
        if self.baseline_kind == "drift":
            if self.pollutant_name in X.columns and f"{self.pollutant_name}_lag_1" in X.columns and f"{self.pollutant_name}_lag_24" in X.columns:
                return (X[self.pollutant_name] + (float(self.horizon_name) / 24.0) * (X[f"{self.pollutant_name}_lag_1"] - X[f"{self.pollutant_name}_lag_24"])).to_numpy()
        if self.pollutant_name in X.columns:
            return X[self.pollutant_name].to_numpy()
        return np.full(len(X), np.nan)


def fit_final_model_for_target(df: pd.DataFrame, cfg: Config, pollutant: str, horizon: int, target_col: str, model_name: str) -> Dict[str, Any]:
    train_df = df.dropna(subset=[target_col]).copy()
    exclude = {target_col, "timestamp", f"pm25_h6", f"pm25_h12", f"pm25_h24", f"pm25_h48", f"pm10_h6", f"pm10_h12", f"pm10_h24", f"pm10_h48"}
    num_cols, cat_cols = infer_feature_columns(train_df, exclude)
    feature_cols = num_cols + cat_cols
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(float)
    if model_name in BASELINE_MODELS:
        model = DirectBaselineModel(pollutant, horizon, baseline_kind=model_name)
        return {"model": model, "feature_names": feature_cols, "numeric_columns": num_cols, "categorical_columns": cat_cols, "target": target_col, "pollutant": pollutant, "horizon": horizon, "model_name": model_name}
    pipe = train_sklearn_style_model(model_name, X_train, y_train, num_cols, cat_cols, cfg)
    return {"model": pipe, "feature_names": feature_cols, "numeric_columns": num_cols, "categorical_columns": cat_cols, "target": target_col, "pollutant": pollutant, "horizon": horizon, "model_name": model_name}


# =============================================================================
# 9) Train / evaluate
# =============================================================================


def get_target_pairs(cfg: Config, df: pd.DataFrame) -> List[Tuple[str, int, str]]:
    pairs = []
    for pollutant in ["pm25", "pm10"]:
        if cfg.target in {pollutant, "both"} and pollutant in df.columns:
            for h in cfg.horizons:
                tgt = f"{pollutant}_h{int(h)}"
                if tgt in df.columns:
                    pairs.append((pollutant, int(h), tgt))
    return pairs


def fold_train_eval(df: pd.DataFrame, cfg: Config, pair: Tuple[str, int, str], fold: Fold, regime_label: str, model_names: List[str], runtime_started_at: float) -> Tuple[pd.DataFrame, List[pd.DataFrame], Optional[Dict[str, Any]], List[str]]:
    pollutant, horizon, target_col = pair
    train_df = df[df["timestamp"] < fold.train_end].dropna(subset=[target_col]).copy()
    val_df = df[(df["timestamp"] >= fold.val_start) & (df["timestamp"] < fold.val_end)].dropna(subset=[target_col]).copy()
    if train_df.empty or val_df.empty:
        return pd.DataFrame(), [], None, []
    exclude = {target_col, "timestamp", f"pm25_h6", f"pm25_h12", f"pm25_h24", f"pm25_h48", f"pm10_h6", f"pm10_h12", f"pm10_h24", f"pm10_h48"}
    num_cols, cat_cols = infer_feature_columns(train_df, exclude)
    feature_cols = num_cols + cat_cols
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(float)
    X_val = val_df[feature_cols].copy()
    y_val = val_df[target_col].astype(float)
    metric_rows = []
    oof_rows = []
    trained_names: List[str] = []
    base_models = baseline_prediction_map(val_df, pollutant, horizon)
    for mname, preds in base_models.items():
        pred_df = pd.DataFrame({"timestamp": val_df["timestamp"], "station_id": val_df["station_id"], target_col: y_val, "prediction": preds})
        metric_rows.append({**metric_frame_from_predictions(pred_df, target_col, "prediction", mname, fold.fold_id, pollutant, horizon), "regime": regime_label})
        oof_rows.append(pd.DataFrame({"timestamp": val_df["timestamp"], "station_id": val_df["station_id"], "target": target_col, "pollutant": pollutant, "horizon": horizon, "model": mname, "fold": fold.fold_id, "y_true": y_val, "y_pred": preds}))
        PROGRESS.tick(regime_label, str(fold.fold_id), target_col, mname)
        trained_names.append(mname)
    best_bundle = None
    for mname in model_names:
        if mname == "catboost" and not CATBOOST_AVAILABLE:
            continue
        if mname == "xgboost" and not XGBOOST_AVAILABLE:
            continue
        if mname == "nhits" and not NEURALFORECAST_AVAILABLE:
            continue
        if mname in {"random_forest", "extra_trees"} and (time.time() - runtime_started_at) / 60.0 > cfg.max_runtime_minutes * 0.75:
            LOGGER.info(f"Skipping {mname} for {target_col}: runtime budget is getting tight.")
            continue
        try:
            if mname == "nhits":
                pred = train_nhits_benchmark(train_df, val_df, pollutant, horizon, target_col, cfg)
                if pred is None:
                    continue
                pipe = None
            else:
                pipe = train_model_with_validation(mname, X_train, y_train, X_val, y_val, num_cols, cat_cols, cfg)
                pred = predict_trained_model(pipe, X_val)
            pred_df = pd.DataFrame({"timestamp": val_df["timestamp"], "station_id": val_df["station_id"], target_col: y_val, "prediction": pred})
            metric_rows.append({**metric_frame_from_predictions(pred_df, target_col, "prediction", mname, fold.fold_id, pollutant, horizon), "regime": regime_label})
            oof_rows.append(pd.DataFrame({"timestamp": val_df["timestamp"], "station_id": val_df["station_id"], "target": target_col, "pollutant": pollutant, "horizon": horizon, "model": mname, "fold": fold.fold_id, "y_true": y_val, "y_pred": pred}))
            PROGRESS.tick(regime_label, str(fold.fold_id), target_col, mname)
            trained_names.append(mname)
            if best_bundle is None or mname in {"lightgbm", "catboost", "xgboost"}:
                best_bundle = {"model": pipe, "feature_names": feature_cols, "numeric_columns": num_cols, "categorical_columns": cat_cols, "target": target_col, "pollutant": pollutant, "horizon": horizon, "model_name": mname}
        except Exception as exc:
            LOGGER.warning(f"{mname} failed for {target_col} fold {fold.fold_id}: {exc}")
    return pd.DataFrame(metric_rows), oof_rows, best_bundle, trained_names


def train_and_evaluate_models(cfg: Config, df: pd.DataFrame) -> Dict[str, Any]:
    runtime_started_at = time.time()
    sweep_cfg = Config(**{**cfg.__dict__})
    sweep_cfg.horizons = get_sweep_horizons(cfg)
    target_pairs = get_target_pairs(sweep_cfg, df)
    if not target_pairs:
        raise ValueError("No trainable targets found")
    all_metrics = []
    all_oof = []
    saved_models: Dict[str, Dict[str, Any]] = {}
    trained_models: List[str] = []
    skipped_models: List[str] = []
    if not cfg.enable_lasso:
        skipped_models.append("lasso:disabled_by_default")
    if cfg.enable_xgboost and not XGBOOST_AVAILABLE:
        skipped_models.append("xgboost:not_installed")
    if cfg.enable_nhits and not NEURALFORECAST_AVAILABLE:
        skipped_models.append("nhits:not_installed")
    global_summary = generate_station_summary(df)
    top_station_ids = select_top_station_ids(global_summary, cfg.top_stations_count)
    regimes = {
        "global": df.copy(),
        "top_stations": df[df["station_id"].astype(str).isin(set(top_station_ids))].copy() if top_station_ids else df.iloc[0:0].copy(),
    }
    model_candidates = get_model_sweep_names(cfg, 0.0)
    total_tasks = len(regimes) * max(1, len(target_pairs)) * max(1, cfg.folds) * (len(model_candidates) + len(BASELINE_MODELS))
    PROGRESS.start(total_tasks)
    for regime_label, regime_df in regimes.items():
        if regime_df.empty:
            skipped_models.append(f"{regime_label}:empty_regime")
            continue
        folds = rolling_origin_splits(regime_df, sweep_cfg)
        if not folds:
            skipped_models.append(f"{regime_label}:no_folds")
            continue
        active_models = get_model_sweep_names(cfg, (time.time() - runtime_started_at) / 60.0)
        for pair in target_pairs:
            for fold in folds:
                fold_metrics, oof_rows, best_bundle, trained_names = fold_train_eval(regime_df, sweep_cfg, pair, fold, regime_label, active_models, runtime_started_at)
                if not fold_metrics.empty:
                    all_metrics.append(fold_metrics)
                all_oof.extend(oof_rows)
                trained_models.extend(trained_names)
                if best_bundle is not None and regime_label == "global":
                    target_name = best_bundle["target"]
                    if target_name not in saved_models or best_bundle["model_name"] in {"lightgbm", "catboost", "xgboost"}:
                        saved_models[target_name] = best_bundle
    fold_metrics = pd.concat(all_metrics, ignore_index=True) if all_metrics else pd.DataFrame()
    oof = pd.concat(all_oof, ignore_index=True) if all_oof else pd.DataFrame()
    if not oof.empty:
        oof["residual"] = oof["y_true"] - oof["y_pred"]
    leaderboard = aggregate_leaderboard(fold_metrics) if not fold_metrics.empty else pd.DataFrame()
    winner_scores = select_winner(leaderboard) if not leaderboard.empty else pd.DataFrame()
    return {
        "fold_metrics": fold_metrics,
        "oof_predictions": oof,
        "leaderboard": leaderboard,
        "winner_scores": winner_scores,
        "saved_models": saved_models,
        "trained_models": sorted(set(trained_models)),
        "skipped_models": sorted(set(skipped_models)),
        "top_station_ids": top_station_ids,
    }


# =============================================================================
# 10) Plots + report
# =============================================================================


def _save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_fold_metrics(fold_metrics: pd.DataFrame, cfg: Config) -> None:
    if fold_metrics.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    sub = fold_metrics.groupby(["fold", "model"], as_index=False)["mae"].mean()
    for model, g in sub.groupby("model"):
        ax.plot(g["fold"], g["mae"], marker="o", label=model)
    ax.set_title("Fold-wise MAE")
    ax.set_xlabel("Fold")
    ax.set_ylabel("MAE")
    ax.legend(fontsize=8, ncol=2)
    _save_plot(cfg.artifacts_dir / "plots" / "fold_wise_metric_plot.png")


def plot_horizon_metrics(leaderboard: pd.DataFrame, cfg: Config, target: str) -> None:
    sub = leaderboard[leaderboard["target"] == target]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    for model, g in sub.groupby("model"):
        ax.plot(g["horizon"], g["mae_mean"], marker="o", label=model)
    ax.set_title(f"Horizon-wise MAE for {target}")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("MAE")
    ax.legend(fontsize=8, ncol=2)
    _save_plot(cfg.artifacts_dir / "plots" / f"horizon_wise_metric_plot_{target}.png")


def plot_actual_vs_forecast(oof: pd.DataFrame, cfg: Config, target_col: str, pred_col: str) -> None:
    if oof.empty:
        return
    sample = oof.sort_values("timestamp").tail(min(800, len(oof)))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(sample["timestamp"], sample[target_col], label="actual", linewidth=1)
    ax.plot(sample["timestamp"], sample[pred_col], label="forecast", linewidth=1)
    ax.set_title(f"Actual vs Forecast: {target_col}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel(target_col)
    ax.legend()
    _save_plot(cfg.artifacts_dir / "plots" / "actual_vs_forecast.png")


def plot_residual_histogram(oof: pd.DataFrame, cfg: Config) -> None:
    if oof.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist((oof["y_true"] - oof["y_pred"]).dropna(), bins=60, alpha=0.85, color="#4c72b0")
    ax.set_title("Residual histogram")
    _save_plot(cfg.artifacts_dir / "plots" / "residual_histogram.png")


def plot_error_vs_target_level(oof: pd.DataFrame, cfg: Config) -> None:
    if oof.empty:
        return
    tmp = oof[["y_true", "y_pred"]].dropna().copy()
    if tmp.empty:
        return
    tmp["abs_error"] = (tmp["y_true"] - tmp["y_pred"]).abs()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(tmp["y_true"], tmp["abs_error"], alpha=0.35, s=10)
    ax.set_xlabel("Target level")
    ax.set_ylabel("Absolute error")
    ax.set_title("Error vs target level")
    _save_plot(cfg.artifacts_dir / "plots" / "error_vs_target_level.png")


def plot_feature_importance(model_bundle: Dict[str, Any], cfg: Config, target_name: str) -> None:
    model = model_bundle.get("model")
    feature_names = model_bundle.get("feature_names", [])
    if model is None:
        return
    importances = None
    if hasattr(model, "named_steps"):
        est = model.named_steps.get("model")
        if hasattr(est, "feature_importances_"):
            importances = np.asarray(est.feature_importances_).ravel()
        elif hasattr(est, "coef_"):
            importances = np.abs(np.asarray(est.coef_).ravel())
    elif hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_).ravel()
    if importances is None or len(feature_names) == 0:
        return
    n = min(len(importances), len(feature_names))
    order = np.argsort(importances[:n])[::-1][:30]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([feature_names[i] for i in order][::-1], importances[order][::-1])
    ax.set_title(f"Feature importance: {target_name}")
    _save_plot(cfg.artifacts_dir / "plots" / "feature_importance.png")


def generate_report(cfg: Config, audit: SourceAudit, leaderboard: pd.DataFrame, winner_scores: pd.DataFrame, fold_metrics: pd.DataFrame, station_summary: pd.DataFrame, extra_notes: List[str]) -> str:
    def _table_text(df: pd.DataFrame, n: int) -> str:
        if df.empty:
            return "- No data available."
        head = df.head(n)
        try:
            return head.to_markdown(index=False)
        except Exception:
            return "```text\n" + head.to_string(index=False) + "\n```"

    lines = ["# Air Quality KZ One-File Forecasting Report", ""]
    lines += ["## Data Sources", f"- Used sources: {', '.join(audit.sources_used) if audit.sources_used else 'none'}"]
    lines.extend([f"- {m}" for m in audit.source_messages])
    if audit.failed_sources:
        lines.append("- Failed / skipped:")
        lines.extend([f"  - {m}" for m in audit.failed_sources])
    lines += ["", "## Coverage", f"- Stations in cleaned dataset: {audit.station_count}", f"- Automatic stations: {audit.automatic_station_count}", f"- Manual stations: {audit.manual_station_count}", f"- Date range: {audit.date_min} .. {audit.date_max}", f"- Station summary rows: {len(station_summary)}", ""]
    lines += ["## Leakage Safeguards", "- Rolling-origin expanding-window CV only.", "- All transforms are based on current/past rows only.", "- Direct targets are created after preprocessing.", "- No target imputation.", "- Fold-specific scaling/imputation for linear models.", ""]
    lines += ["## Leaderboard", _table_text(leaderboard, 20) if not leaderboard.empty else "- No leaderboard available.", "", "## Winner Selection", _table_text(winner_scores, 10) if not winner_scores.empty else "- No winner could be selected.", ""]
    lines += ["## Notes"] + [f"- {n}" for n in extra_notes] + ["", "## Limitations", "- Official Kazakhstan source depends on configured endpoint and API key.", "- Open-Meteo historical forecast features may be less operationally-pure than true reanalysis.", "- AQ historical coverage may be limited and can be skipped honestly.", "- Manual stations are excluded when automatic flags are available."]
    return "\n".join(lines)


def summarize_model_sweep(leaderboard: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if leaderboard.empty:
        empty = pd.DataFrame()
        return {"summary": empty, "by_regime": empty, "best_non_baseline": empty}
    summary = (
        leaderboard.groupby(["model", "target", "pollutant", "horizon"], as_index=False)
        .agg(
            mae_mean=("mae_mean", "mean"),
            mae_std=("mae_mean", "std"),
            rmse_mean=("rmse_mean", "mean"),
            smape_mean=("smape_mean", "mean"),
            r2_mean=("r2_mean", "mean"),
            station_macro_mae_mean=("station_macro_mae_mean", "mean"),
            station_macro_rmse_mean=("station_macro_rmse_mean", "mean"),
            top_decile_mae_mean=("top_decile_mae_mean", "mean"),
            winter_mae_mean=("winter_mae_mean", "mean"),
            regimes=("regime", "nunique"),
            n=("n", "sum"),
        )
        .sort_values(["target", "horizon", "mae_mean"])
    )
    by_regime = leaderboard.sort_values(["regime", "target", "horizon", "mae_mean"]).reset_index(drop=True)
    best_non_baseline = summary[~summary["model"].isin(BASELINE_MODELS)].sort_values(["mae_mean", "rmse_mean"]).head(10)
    return {"summary": summary, "by_regime": by_regime, "best_non_baseline": best_non_baseline}


def model_pick(df: pd.DataFrame, sort_cols: List[str], label: str) -> str:
    if df.empty:
        return f"{label}: none"
    row = df.sort_values(sort_cols).iloc[0]
    regime = f" ({row['regime']})" if "regime" in row.index else ""
    return f"{label}: {row['model']}{regime}"


def generate_model_sweep_report(
    cfg: Config,
    dataset_row_count: int,
    station_count: int,
    date_min: str,
    date_max: str,
    trained_models: List[str],
    skipped_models: List[str],
    leaderboard: pd.DataFrame,
    summary: pd.DataFrame,
    by_regime: pd.DataFrame,
    best_non_baseline: pd.DataFrame,
) -> str:
    def _table(df: pd.DataFrame, n: int) -> str:
        if df.empty:
            return "- No data available."
        head = df.head(n)
        try:
            return head.to_markdown(index=False)
        except Exception:
            return "```text\n" + head.to_string(index=False) + "\n```"

    global_rows = by_regime[by_regime["regime"] == "global"] if not by_regime.empty and "regime" in by_regime.columns else pd.DataFrame()
    top_rows = by_regime[by_regime["regime"] == "top_stations"] if not by_regime.empty and "regime" in by_regime.columns else pd.DataFrame()
    best_baseline = summary[summary["model"].isin(BASELINE_MODELS)].sort_values(["mae_mean", "rmse_mean"]).head(1)
    best_overall = summary.sort_values(["mae_mean", "rmse_mean"]).head(1)
    best_24 = summary[summary["horizon"] == 24].sort_values(["mae_mean", "rmse_mean"]).head(1)
    best_48 = summary[summary["horizon"] == 48].sort_values(["mae_mean", "rmse_mean"]).head(1)
    best_top_decile = summary.sort_values(["top_decile_mae_mean", "mae_mean"]).head(1)
    persistence_best = bool(not best_overall.empty and str(best_overall.iloc[0]["model"]) == "persistence")
    lines = ["# Model Sweep Report", ""]
    lines += ["## Dataset Stats", f"- Rows: {dataset_row_count:,}", f"- Stations: {station_count:,}", f"- Date range: {date_min} .. {date_max}", ""]
    lines += ["## Models Trained", f"- {', '.join(trained_models) if trained_models else 'none'}", ""]
    lines += ["## Skipped Models", f"- {', '.join(skipped_models) if skipped_models else 'none'}", ""]
    lines += ["## Global Pooled Results", _table(global_rows, 20), "", "## Top-Stations Results", _table(top_rows, 20), ""]
    lines += ["## Best Baseline", _table(best_baseline, 5), "", "## Best Non-Baseline", _table(best_non_baseline, 10), ""]
    lines += ["## Winner Summary", model_pick(best_overall, ["mae_mean", "rmse_mean"], "Best overall"), model_pick(best_non_baseline, ["mae_mean", "rmse_mean"], "Best non-baseline"), model_pick(best_24, ["mae_mean", "rmse_mean"], "Best 24h"), model_pick(best_48, ["mae_mean", "rmse_mean"], "Best 48h"), model_pick(best_top_decile, ["top_decile_mae_mean", "mae_mean"], "Best top-decile"), ""]
    lines += ["## Recommendation", "- Persistence remains the best model for the current feature set and setup." if persistence_best else "- A non-baseline model improved over persistence in this controlled sweep.", "- MVP deployment recommendation: use the simplest model that wins honestly on the chosen regime and horizon."]
    return "\n".join(lines)


# =============================================================================
# 11) Inference / predict mode
# =============================================================================


@dataclass
class ModelBundle:
    target_models: Dict[str, Dict[str, Any]]
    feature_columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    target_meta: Dict[str, Any]
    winner_model_name: str
    run_info: Dict[str, Any] = field(default_factory=dict)


def load_model_bundle(model_path: str) -> ModelBundle:
    obj = joblib.load(model_path)
    if isinstance(obj, ModelBundle):
        return obj
    if isinstance(obj, dict) and "target_models" in obj:
        return ModelBundle(**obj)
    raise ValueError("Unsupported model bundle format")


def predict_with_bundle(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    df = coerce_schema(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    df = build_hourly_station_grid(df)
    df = add_time_features(df)
    df = feature_engineer(df)
    out = df[["timestamp", "station_id"]].copy()
    for target_name, meta in bundle.target_models.items():
        model = meta["model"]
        feature_cols = meta["feature_names"]
        for c in feature_cols:
            if c not in df.columns:
                df[c] = np.nan
        X = df[feature_cols].copy()
        try:
            pred = model.predict(X)
        except Exception as exc:
            LOGGER.warning(f"Predict failed for {target_name}: {exc}")
            pred = np.full(len(df), np.nan)
        out[f"pred_{target_name}"] = pred
    return out


# =============================================================================
# 12) Main pipeline
# =============================================================================


def train_pipeline(cfg: Config) -> None:
    cfg.ensure_dirs()
    set_seed(cfg.random_seed)
    ground, audit = load_ground_truth(cfg)
    cfg = maybe_soften_thresholds_for_small_dataset(cfg, ground)
    ground = filter_and_align_ground_truth(ground, cfg)
    start_ts = parse_date(cfg.start_date) or pd.to_datetime(ground["timestamp"].min(), utc=True)
    end_ts = parse_date(cfg.end_date) or pd.to_datetime(ground["timestamp"].max(), utc=True)
    stations = ground[["station_id", "lat", "lon"]].drop_duplicates() if {"lat", "lon"}.issubset(ground.columns) else pd.DataFrame()
    weather_df, weather_logs = fetch_open_meteo_weather(stations, start_ts, end_ts, cfg, use_historical_forecast=cfg.use_archived_forecast_features)
    aq_df, aq_logs = fetch_open_meteo_air_quality(stations, start_ts, end_ts, cfg)
    aai_df, aai_logs = fetch_almaty_air_initiative(stations, start_ts, end_ts, cfg)
    extra_notes = weather_logs + aq_logs + aai_logs
    merged, station_summary, preprocess_audit = preprocess_and_merge(ground, cfg, weather_df, aq_df, aai_df)
    audit.sources_used = list(dict.fromkeys(audit.sources_used + preprocess_audit.sources_used))
    audit.source_messages.extend(preprocess_audit.source_messages)
    audit.failed_sources.extend(preprocess_audit.failed_sources)
    audit.station_count = preprocess_audit.station_count
    audit.automatic_station_count = preprocess_audit.automatic_station_count
    audit.manual_station_count = preprocess_audit.manual_station_count
    audit.date_min = preprocess_audit.date_min
    audit.date_max = preprocess_audit.date_max
    merged = feature_engineer(merged)
    merged = generate_targets(merged, cfg.horizons)
    merged = maybe_add_risk_flag(merged)
    target_pairs = get_target_pairs(cfg, merged)
    target_cols = [t for _, _, t in target_pairs]
    merged = merged.dropna(subset=target_cols, how="all").reset_index(drop=True)
    merged.to_parquet(cfg.processed_dataset_path, index=False)
    station_summary.to_csv(cfg.station_summary_path, index=False)
    results = train_and_evaluate_models(cfg, merged)
    fold_metrics = results["fold_metrics"]
    oof_predictions = results["oof_predictions"]
    leaderboard = results["leaderboard"]
    winner_scores = results["winner_scores"]
    trained_models = results.get("trained_models", [])
    skipped_models = results.get("skipped_models", [])
    sweep_tables = summarize_model_sweep(leaderboard)
    model_sweep_summary = sweep_tables["summary"]
    model_sweep_by_regime = sweep_tables["by_regime"]
    best_non_baseline = sweep_tables["best_non_baseline"]
    global_winner = choose_global_winner(winner_scores)
    extra_notes.append(f"Global winner family selected for final bundle: {global_winner}")
    saved_models = {}
    for pollutant, horizon, target_name in target_pairs:
        try:
            saved_models[target_name] = fit_final_model_for_target(merged, cfg, pollutant, horizon, target_name, global_winner)
        except Exception as exc:
            LOGGER.warning(f"Final fit failed for {target_name}: {exc}")
    fold_metrics.to_csv(cfg.fold_metrics_path, index=False)
    leaderboard.to_csv(cfg.leaderboard_path, index=False)
    oof_predictions.to_csv(cfg.oof_predictions_path, index=False)
    fold_metrics.to_csv(cfg.model_sweep_full_path, index=False)
    model_sweep_summary.to_csv(cfg.model_sweep_summary_path, index=False)
    model_sweep_by_regime.to_csv(cfg.model_sweep_by_regime_path, index=False)
    best_non_baseline.to_csv(cfg.best_non_baseline_path, index=False)
    target_models = {}
    for target_name, meta in saved_models.items():
        joblib.dump(meta, cfg.artifacts_dir / "models" / f"{target_name}_{meta['model_name']}.joblib")
        target_models[target_name] = meta
    bundle = ModelBundle(
        target_models=target_models,
        feature_columns=sorted(list(set(sum([m["feature_names"] for m in target_models.values()], [])))) if target_models else [],
        numeric_columns=sorted(list(set(sum([m["numeric_columns"] for m in target_models.values()], [])))) if target_models else [],
        categorical_columns=sorted(list(set(sum([m["categorical_columns"] for m in target_models.values()], [])))) if target_models else [],
        target_meta={k: {"pollutant": v["pollutant"], "horizon": v["horizon"], "model_name": v["model_name"]} for k, v in target_models.items()},
        winner_model_name=global_winner,
        run_info={"mode": cfg.mode, "task": cfg.task, "sources_used": audit.sources_used, "station_count": audit.station_count},
    )
    joblib.dump(bundle, cfg.best_model_path)
    if not oof_predictions.empty:
        rep = oof_predictions.copy()
        preferred_target = "pm25_h24" if "pm25_h24" in set(rep["target"]) else rep["target"].dropna().iloc[0]
        rep = rep[(rep["model"] == global_winner) | (rep["model"] == "lightgbm")]
        rep = rep[rep["target"] == preferred_target]
        if rep.empty:
            rep = oof_predictions.copy()
        rep = rep.sort_values("timestamp").tail(min(800, len(rep)))
        plot_actual_vs_forecast(rep.rename(columns={"y_true": "actual", "y_pred": "forecast"}), cfg, "actual", "forecast")
        plot_residual_histogram(rep, cfg)
        plot_error_vs_target_level(rep, cfg)
    plot_fold_metrics(fold_metrics, cfg)
    if not leaderboard.empty:
        for target_name in leaderboard["target"].dropna().unique()[:4]:
            plot_horizon_metrics(leaderboard, cfg, target_name)
    if target_models:
        first_target = next(iter(target_models.keys()))
        plot_feature_importance(target_models[first_target], cfg, first_target)
    report = generate_report(cfg, audit, leaderboard, winner_scores, fold_metrics, station_summary, extra_notes)
    cfg.report_path.write_text(report, encoding="utf-8")
    sweep_report = generate_model_sweep_report(
        cfg=cfg,
        dataset_row_count=len(ground),
        station_count=int(ground["station_id"].astype(str).nunique()) if not ground.empty else 0,
        date_min=str(ground["timestamp"].min()) if not ground.empty else None,
        date_max=str(ground["timestamp"].max()) if not ground.empty else None,
        trained_models=trained_models,
        skipped_models=skipped_models,
        leaderboard=leaderboard,
        summary=model_sweep_summary,
        by_regime=model_sweep_by_regime,
        best_non_baseline=best_non_baseline,
    )
    cfg.model_sweep_report_path.write_text(sweep_report, encoding="utf-8")
    LOGGER.info(f"Training complete. Global winner: {global_winner}. Best model saved to {cfg.best_model_path}")


def predict_pipeline(cfg: Config) -> None:
    cfg.ensure_dirs()
    if not cfg.input_ground:
        raise ValueError("--input-ground required for predict")
    if not cfg.model_path:
        raise ValueError("--model-path required for predict")
    bundle = load_model_bundle(cfg.model_path)
    df = safe_read_file(cfg.input_ground)
    preds = predict_with_bundle(bundle, df)
    out_path = cfg.artifacts_dir / "predictions" / f"predictions_{int(time.time())}.csv"
    preds.to_csv(out_path, index=False)
    LOGGER.info(f"Saved predictions to {out_path}")


# =============================================================================
# 13) CLI
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> Config:
    parser = argparse.ArgumentParser(description="Air quality forecasting pipeline for Kazakhstan")
    parser.add_argument("--mode", choices=["auto_download", "user_csv", "hybrid"], default="hybrid")
    parser.add_argument("--task", choices=["train", "predict"], default="train")
    parser.add_argument("--input-ground", dest="input_ground", default=None)
    parser.add_argument("--model-path", dest="model_path", default=None)
    parser.add_argument("--target", choices=["pm25", "pm10", "both"], default="both")
    parser.add_argument("--horizons", nargs="+", type=int, default=[6, 12, 24, 48])
    parser.add_argument("--cities", nargs="+", default=None)
    parser.add_argument("--station-ids", nargs="+", default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--use-archived-forecast-features", action="store_true")
    parser.add_argument("--enable-lasso", action="store_true")
    parser.add_argument("--enable-xgboost", action="store_true")
    parser.add_argument("--enable-nhits", action="store_true")
    parser.add_argument("--enable-chronos", action="store_true")
    parser.add_argument("--max-runtime-minutes", type=float, default=35.0)
    parser.add_argument("--max-nhits-runtime-minutes", type=float, default=8.0)
    parser.add_argument("--warmup-days", type=int, default=180)
    parser.add_argument("--val-window-days", type=int, default=28)
    parser.add_argument("--step-days", type=int, default=28)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--min-history-days", type=int, default=180)
    parser.add_argument("--max-missing-ratio", type=float, default=0.40)
    parser.add_argument("--min-valid-pm25-points", type=int, default=500)
    parser.add_argument("--min-valid-pm10-points", type=int, default=500)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args(argv)
    return Config(
        mode=args.mode,
        task=args.task,
        input_ground=args.input_ground,
        model_path=args.model_path,
        target=args.target,
        horizons=args.horizons,
        cities=args.cities,
        station_ids=args.station_ids,
        start_date=args.start_date,
        end_date=args.end_date,
        use_archived_forecast_features=args.use_archived_forecast_features,
        enable_lasso=args.enable_lasso,
        enable_xgboost=args.enable_xgboost,
        enable_nhits=args.enable_nhits,
        enable_chronos=args.enable_chronos,
        max_runtime_minutes=args.max_runtime_minutes,
        max_nhits_runtime_minutes=args.max_nhits_runtime_minutes,
        warmup_days=args.warmup_days,
        val_window_days=args.val_window_days,
        step_days=args.step_days,
        folds=args.folds,
        min_history_days=args.min_history_days,
        max_missing_ratio=args.max_missing_ratio,
        min_valid_pm25_points=args.min_valid_pm25_points,
        min_valid_pm10_points=args.min_valid_pm10_points,
        random_seed=args.random_seed,
        artifacts_dir=Path(args.artifacts_dir),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    global LOGGER
    LOGGER = setup_logging(cfg.verbose)
    set_seed(cfg.random_seed)
    cfg.ensure_dirs()
    if cfg.task == "train":
        train_pipeline(cfg)
    elif cfg.task == "predict":
        predict_pipeline(cfg)
    else:
        raise ValueError(f"Unsupported task: {cfg.task}")


if __name__ == "__main__":
    main()
