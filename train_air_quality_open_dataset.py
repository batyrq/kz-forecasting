from __future__ import annotations

import argparse
import copy
import csv
import gzip
import importlib.util
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# =============================================================================
# 1) Bootstrap dependencies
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
    "boto3": "boto3",
    "reverse_geocoder": "reverse_geocoder",
}


def _install_if_missing(import_name: str, pip_name: str) -> None:
    if importlib.util.find_spec(import_name) is not None:
        return
    print(f"[bootstrap] Installing missing dependency: {pip_name}", file=sys.stderr)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pip_name])


for _imp, _pip in REQUIRED_PACKAGES.items():
    _install_if_missing(_imp, _pip)

import boto3  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import reverse_geocoder as rg  # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config as BotoConfig  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Lasso, Ridge  # noqa: E402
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


# =============================================================================
# 2) Logging / config
# =============================================================================


def setup_logging(verbose: bool = True) -> logging.Logger:
    logger = logging.getLogger("train_air_quality_open_dataset")
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


LOGGER = setup_logging(True)


@dataclass
class Config:
    mode: str = "auto"
    target: str = "both"
    horizons: List[int] = field(default_factory=lambda: [24, 48])
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    raw_dir: Path = field(default_factory=lambda: Path("data/raw"))
    scope: str = "auto"  # auto | kz | central_asia | global
    max_locations_per_scope: int = 8
    discovery_sample_locations: int = 90
    manifest_key_limit: int = 30
    lookback_days: int = 120
    warmup_days: int = 60
    val_window_days: int = 14
    step_days: int = 14
    folds: int = 3
    min_history_days: int = 30
    max_missing_ratio: float = 0.55
    min_valid_pm25_points: int = 150
    min_valid_pm10_points: int = 150
    use_historical_forecast_weather: bool = False
    fast_mode: bool = True
    max_scope_search_minutes: float = 2.0
    max_archive_files_to_inspect_per_scope: int = 30
    max_download_files_per_scope: int = 20
    max_history_days_to_keep: int = 120
    max_rows_per_station: int = 4000
    max_total_runtime_minutes: float = 12.0
    max_training_runtime_minutes: float = 8.0
    enable_lasso: bool = False
    enable_xgboost: bool = False
    enable_catboost: bool = True
    enable_nhits: bool = False
    random_seed: int = 42
    verbose: bool = True
    station_ids: Optional[List[str]] = None
    cities: Optional[List[str]] = None
    input_file: Optional[str] = None
    model_path: Optional[str] = None

    def ensure_dirs(self) -> None:
        for p in [
            self.artifacts_dir,
            self.artifacts_dir / "metrics",
            self.artifacts_dir / "plots",
            self.artifacts_dir / "models",
            self.artifacts_dir / "reports",
            self.artifacts_dir / "predictions",
            self.raw_dir,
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
    def oof_path(self) -> Path:
        return self.artifacts_dir / "predictions" / "oof_predictions.csv"

    @property
    def report_path(self) -> Path:
        return self.artifacts_dir / "reports" / "report.md"

    @property
    def best_bundle_path(self) -> Path:
        return self.artifacts_dir / "models" / "best_model.joblib"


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
    tick_times: List[float] = field(default_factory=list)

    def start(self, total_tasks: int) -> None:
        self.total_tasks = max(1, int(total_tasks))
        self.completed_tasks = 0
        self.started_at = time.time()
        self.tick_times = []

    def elapsed_seconds(self) -> int:
        return int(time.time() - self.started_at)

    def avg_seconds_per_task(self) -> float:
        if self.completed_tasks <= 0:
            return 0.0
        return (time.time() - self.started_at) / float(self.completed_tasks)

    def estimated_remaining_seconds(self) -> Optional[int]:
        if self.completed_tasks <= 0 or self.total_tasks <= self.completed_tasks:
            return 0
        remaining = (self.total_tasks - self.completed_tasks) * self.avg_seconds_per_task()
        return max(0, int(round(remaining)))

    def tick(self, stage: str, meta: str = "") -> None:
        self.completed_tasks += 1
        now = time.time()
        self.tick_times.append(now)
        eta = self.estimated_remaining_seconds()
        suffix = f" {meta}" if meta else ""
        LOGGER.info(
            f"[progress] step {self.completed_tasks}/{self.total_tasks} | "
            f"elapsed={self.elapsed_seconds()}s | eta={eta if eta is not None else '?'}s | "
            f"stage={stage}{suffix}"
        )

    def final_eta_error_seconds(self) -> Optional[int]:
        if len(self.tick_times) < 2 or self.total_tasks <= 1:
            return None
        predicted_finish = self.tick_times[-2] + self.avg_seconds_per_task()
        return int(abs(predicted_finish - self.tick_times[-1]))


PROGRESS = ProgressTracker()
RUN_STARTED_AT = time.time()


# =============================================================================
# 3) Utility functions
# =============================================================================


def as_list(v: Optional[Sequence[str] | str]) -> Optional[List[str]]:
    if v is None:
        return None
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    return list(v)


def parse_date(v: Optional[str]) -> Optional[pd.Timestamp]:
    if not v:
        return None
    ts = pd.to_datetime(v, utc=True, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Could not parse date: {v}")
    return ts


def safe_read_file(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    return pd.read_csv(p)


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


def runtime_minutes_since_start() -> float:
    return (time.time() - RUN_STARTED_AT) / 60.0


def training_runtime_minutes_since(started_at: float) -> float:
    return (time.time() - started_at) / 60.0


def within_total_runtime_budget(cfg: Config) -> bool:
    return runtime_minutes_since_start() <= cfg.max_total_runtime_minutes


def within_training_runtime_budget(cfg: Config, training_started_at: float) -> bool:
    return training_runtime_minutes_since(training_started_at) <= cfg.max_training_runtime_minutes


def season_from_month(month: int) -> int:
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def try_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


# =============================================================================
# 4) Schema normalization
# =============================================================================


COLUMN_SYNONYMS = {
    "timestamp": ["timestamp", "datetime", "date", "time", "measurement_time"],
    "station_id": ["station_id", "location_id", "site_id", "station", "id"],
    "station_name": ["station_name", "location", "site_name", "name"],
    "city": ["city", "locality", "town"],
    "country": ["country", "country_code", "cc"],
    "lat": ["lat", "latitude", "y"],
    "lon": ["lon", "lng", "longitude", "long", "x"],
    "pm25": ["pm25", "pm2_5", "pm2.5", "pm_25"],
    "pm10": ["pm10", "pm_10"],
    "no2": ["no2"],
    "no": ["no"],
    "co": ["co"],
    "so2": ["so2"],
    "o3": ["o3"],
    "temperature": ["temperature", "at", "temp", "temperature_2m"],
    "humidity": ["humidity", "relative_humidity", "relative_humidity_2m", "rh"],
    "wind_speed": ["wind_speed", "ws", "windspeed", "wind"],
    "wind_direction": ["wind_direction", "wd", "wind_dir", "wdir"],
    "pressure": ["pressure", "bp", "surface_pressure"],
    "cloud_cover": ["cloud_cover", "cloudcover"],
    "precipitation": ["precipitation", "precip", "rain"],
    "station_type": ["station_type", "type"],
    "elevation": ["elevation", "altitude", "height"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    lower_map = {c.lower().strip(): c for c in df.columns}
    for canon, aliases in COLUMN_SYNONYMS.items():
        for alias in aliases:
            if alias in lower_map:
                rename_map[lower_map[alias]] = canon
                break
    return df.rename(columns=rename_map)


def normalize_bool_like(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    return s.astype(str).str.lower().isin({"1", "true", "t", "yes", "y", "auto", "automatic"}).astype(int)


def coerce_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df.copy())
    if "timestamp" not in df.columns:
        raise ValueError("timestamp column not found")
    for c in ["lat", "lon", "pm25", "pm10", "no2", "no", "co", "so2", "o3", "temperature", "humidity", "wind_speed", "wind_direction", "pressure", "cloud_cover", "precipitation", "elevation"]:
        if c in df.columns:
            df[c] = try_float_series(df[c])
    if "station_id" not in df.columns:
        if "station_name" in df.columns:
            df["station_id"] = df["station_name"].astype(str)
        else:
            df["station_id"] = "station_0"
    df["station_id"] = df["station_id"].astype(str)
    if "station_name" not in df.columns:
        df["station_name"] = df["station_id"]
    if "city" not in df.columns:
        df["city"] = np.nan
    if "country" not in df.columns:
        df["country"] = np.nan
    if "station_type" not in df.columns:
        df["station_type"] = "unknown"
    if "is_automatic" in df.columns:
        df["is_automatic"] = normalize_bool_like(df["is_automatic"])
    else:
        df["is_automatic"] = np.nan
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["hour"] = ts.dt.hour.astype("Int64")
    df["day_of_week"] = ts.dt.dayofweek.astype("Int64")
    df["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)
    df["month"] = ts.dt.month.astype("Int64")
    df["season"] = ts.dt.month.map(lambda x: season_from_month(int(x)) if pd.notna(x) else np.nan).astype("Int64")
    return df


# =============================================================================
# 5) OpenAQ AWS archive discovery and loading
# =============================================================================


BUCKET_NAME = "openaq-data-archive"
BUCKET_PREFIX = "records/csv.gz/"


def s3_client_unsigned():
    return boto3.client(
        "s3",
        config=BotoConfig(signature_version=UNSIGNED, retries={"max_attempts": 5, "mode": "standard"}),
        region_name="us-east-1",
    )


def list_common_prefixes(prefix: str) -> List[str]:
    s3 = s3_client_unsigned()
    paginator = s3.get_paginator("list_objects_v2")
    prefixes: List[str] = []
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            p = cp.get("Prefix")
            if p:
                prefixes.append(p)
    return sorted(set(prefixes))


def list_keys(prefix: str, limit: Optional[int] = None) -> List[str]:
    s3 = s3_client_unsigned()
    paginator = s3.get_paginator("list_objects_v2")
    keys: List[str] = []
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj.get("Key")
            if key:
                keys.append(key)
                if limit is not None and len(keys) >= limit:
                    return keys
    return keys


def key_to_date(key: str) -> Optional[pd.Timestamp]:
    m = re.search(r"(\d{8})\.csv\.gz$", key)
    if not m:
        return None
    return pd.to_datetime(m.group(1), format="%Y%m%d", utc=True, errors="coerce")


def download_key_to_cache(key: str, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    local = raw_dir / key.replace("/", "__")
    if local.exists():
        return local
    s3 = s3_client_unsigned()
    s3.download_file(BUCKET_NAME, key, str(local))
    return local


def load_gz_csv(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rb") as f:
        data = f.read()
    return pd.read_csv(io.BytesIO(data))


def normalize_openaq_measurements(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df.copy())
    rename_map = {}
    lower_cols = {c.lower(): c for c in df.columns}
    for source, target in [
        ("location_id", "station_id"),
        ("sensor_id", "sensor_id"),
        ("location", "station_name"),
        ("datetime", "timestamp"),
        ("lat", "lat"),
        ("lon", "lon"),
        ("parameter", "parameter"),
        ("unit", "unit"),
        ("units", "unit"),
        ("value", "value"),
    ]:
        if source in lower_cols:
            rename_map[lower_cols[source]] = target
    df = df.rename(columns=rename_map)
    for c in ["station_id", "station_name", "parameter", "unit"]:
        if c in df.columns:
            df[c] = df[c].astype(str)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    for c in ["lat", "lon", "value"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def reverse_geocode_country(lat: float, lon: float) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    try:
        result = rg.search([(lat, lon)], mode=1)
        if not result:
            return None, None, None
        item = result[0]
        return item.get("cc"), item.get("name"), item.get("admin1")
    except Exception:
        return None, None, None


def region_codes(level: str) -> Optional[set]:
    if level == "kazakhstan":
        return {"KZ"}
    if level == "central_asia":
        return {"KZ", "KG", "UZ", "TJ", "TM"}
    if level == "broader_region":
        return {"KZ", "KG", "UZ", "TJ", "TM", "RU", "CN", "AF", "IR", "PK", "MN"}
    if level == "global":
        return None
    raise ValueError(level)


def scope_order(scope: str, fast_mode: bool = False) -> List[str]:
    if scope == "kazakhstan":
        return ["kazakhstan"]
    if scope == "central_asia":
        return ["kazakhstan", "central_asia"]
    if scope == "broader_region":
        return ["kazakhstan", "central_asia", "broader_region"]
    if scope == "global":
        return ["global"]
    if fast_mode:
        return ["kazakhstan", "central_asia", "global"]
    return ["kazakhstan", "central_asia", "broader_region", "global"]


def rank_location_manifest(index: pd.DataFrame) -> pd.DataFrame:
    if index.empty:
        return index
    ranked = index.copy()
    for col in ["sample_pm25", "sample_pm10", "sample_n_rows", "n_keys_scanned", "span_days"]:
        if col in ranked.columns:
            ranked[col] = pd.to_numeric(ranked[col], errors="coerce").fillna(0)
    if "last_date" in ranked.columns:
        ranked["last_date_dt"] = pd.to_datetime(ranked["last_date"], utc=True, errors="coerce")
    else:
        ranked["last_date_dt"] = pd.NaT
    ranked["recency_score"] = ranked["last_date_dt"].map(lambda x: x.value if pd.notna(x) else 0)
    ranked["pm_score"] = ranked.get("sample_pm25", 0) + ranked.get("sample_pm10", 0)
    return ranked.sort_values(["recency_score", "pm_score", "sample_n_rows", "span_days", "n_keys_scanned"], ascending=False).reset_index(drop=True)


def inspect_archive_locations(cfg: Config) -> pd.DataFrame:
    cache_path = cfg.raw_dir / "openaq_location_manifest.csv"
    if cache_path.exists():
        try:
            cached = pd.read_csv(cache_path)
            if not cached.empty:
                return rank_location_manifest(cached)
        except Exception:
            pass

    prefixes = list_common_prefixes(BUCKET_PREFIX)
    if len(prefixes) > cfg.discovery_sample_locations:
        rng = np.random.default_rng(cfg.random_seed)
        prefixes = sorted(rng.choice(prefixes, size=cfg.discovery_sample_locations, replace=False).tolist())
    records: List[Dict[str, Any]] = []
    LOGGER.info(f"Discovered {len(prefixes)} archive location prefixes")
    for i, prefix in enumerate(prefixes, start=1):
        location_id = prefix.rstrip("/").split("locationid=")[-1]
        sample_keys = list_keys(prefix, limit=cfg.manifest_key_limit)
        if not sample_keys:
            continue
        sample_key = sample_keys[-1]
        try:
            local = download_key_to_cache(sample_key, cfg.raw_dir / "openaq_samples")
            sample = load_gz_csv(local)
            sample = normalize_openaq_measurements(sample)
            if sample.empty:
                continue
            sample = sample.dropna(subset=["lat", "lon"])
            if sample.empty:
                continue
            row = sample.iloc[0]
            cc, city_guess, admin1 = reverse_geocode_country(float(row["lat"]), float(row["lon"]))
            counts = sample["parameter"].astype(str).str.lower().value_counts().to_dict() if "parameter" in sample.columns else {}
            first_date = key_to_date(sample_keys[0])
            last_date = key_to_date(sample_keys[-1])
            span_days = float((last_date - first_date).days) if first_date is not None and last_date is not None else np.nan
            records.append(
                {
                    "location_id": str(location_id),
                    "prefix": prefix,
                    "sample_key": sample_key,
                    "station_name": str(row.get("station_name", "")),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "country_code": cc,
                    "city_guess": city_guess,
                    "admin1_guess": admin1,
                    "sample_pm25": int(counts.get("pm25", 0)),
                    "sample_pm10": int(counts.get("pm10", 0)),
                    "sample_n_rows": int(len(sample)),
                    "n_keys_scanned": int(len(sample_keys)),
                    "first_date": first_date.isoformat() if first_date is not None else None,
                    "last_date": last_date.isoformat() if last_date is not None else None,
                    "span_days": span_days,
                }
            )
        except Exception as exc:
            LOGGER.warning(f"Location sample failed for {prefix}: {exc}")
        if i % 25 == 0:
            LOGGER.info(f"Scanned {i}/{len(prefixes)} location prefixes")
    index = pd.DataFrame(records)
    if not index.empty:
        index = rank_location_manifest(index)
        index.to_csv(cache_path, index=False)
    return index


def infer_location_scope(index: pd.DataFrame, level: str) -> pd.DataFrame:
    codes = region_codes(level)
    if codes is None:
        return rank_location_manifest(index.copy())
    return rank_location_manifest(index[index["country_code"].astype(str).isin(codes)].copy())


def list_location_keys_in_window(location_id: str, start_date: pd.Timestamp, end_date: pd.Timestamp, cfg: Optional[Config] = None) -> List[str]:
    prefix = f"{BUCKET_PREFIX}locationid={location_id}/"
    manifest_dir = (cfg.raw_dir if cfg is not None else Path("data/raw")) / "openaq_key_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"location_{location_id}.csv"
    if manifest_path.exists():
        try:
            manifest = pd.read_csv(manifest_path)
            if "key" in manifest.columns:
                keys = manifest["key"].dropna().astype(str).tolist()
            else:
                keys = []
        except Exception:
            keys = []
    else:
        limit = cfg.max_archive_files_to_inspect_per_scope if cfg is not None and cfg.max_archive_files_to_inspect_per_scope > 0 else None
        keys = list_keys(prefix, limit=limit)
        if keys:
            pd.DataFrame({"key": keys}).to_csv(manifest_path, index=False)
    out = []
    for key in keys:
        d = key_to_date(key)
        if d is None:
            continue
        if start_date <= d <= end_date:
            out.append(key)
    out = sorted(out, reverse=True)
    if cfg is not None and cfg.max_download_files_per_scope > 0:
        out = out[: cfg.max_download_files_per_scope]
    return sorted(out)


def download_location_measurements(location_id: str, keys: Sequence[str], raw_dir: Path) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for key in keys:
        try:
            local = download_key_to_cache(key, raw_dir / "openaq_archive")
            df = load_gz_csv(local)
            df = normalize_openaq_measurements(df)
            if df.empty:
                continue
            frames.append(df)
        except Exception as exc:
            LOGGER.warning(f"Failed to download/parse {key}: {exc}")
    return frames


def narrow_to_wide_hourly(df: pd.DataFrame, scope_level: str, station_meta: pd.Series) -> pd.DataFrame:
    df = df.copy()
    if "parameter" not in df.columns or "value" not in df.columns:
        return pd.DataFrame()
    df["parameter"] = df["parameter"].astype(str).str.lower()
    df = df[df["parameter"].isin({"pm25", "pm10", "no2", "no", "co", "so2", "o3"})]
    if df.empty:
        return pd.DataFrame()
    # Keep only µg/m3-like units when available; log other units rather than silently inventing conversions.
    if "unit" in df.columns:
        unit_mask = df["unit"].astype(str).str.lower().str.contains("µg|ug|ug/m|ugm|ugm3|ug/m³|ug/m3|µg/m³", regex=True, na=False)
        if unit_mask.any():
            df = df[unit_mask | df["unit"].isna()]
    df = df.dropna(subset=["timestamp", "value"])
    if df.empty:
        return pd.DataFrame()
    pivot = (
        df.pivot_table(
            index=["station_id", "station_name", "timestamp", "lat", "lon"],
            columns="parameter",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
    )
    pivot.columns.name = None
    pivot = pivot.rename(columns={"pm25": "pm25", "pm10": "pm10"})
    pivot["country"] = station_meta.get("country_code")
    pivot["city"] = station_meta.get("city_guess") or station_meta.get("admin1_guess")
    pivot["scope_level"] = scope_level
    return coerce_schema(pivot)


def station_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("station_id"):
        g = g.sort_values("timestamp")
        span_days = (g["timestamp"].max() - g["timestamp"].min()).total_seconds() / 86400.0 if len(g) else 0.0
        rows.append(
            {
                "station_id": sid,
                "station_name": g["station_name"].mode().iloc[0] if "station_name" in g.columns and not g["station_name"].mode().empty else sid,
                "city": g["city"].mode().iloc[0] if "city" in g.columns and not g["city"].mode().empty else np.nan,
                "country": g["country"].mode().iloc[0] if "country" in g.columns and not g["country"].mode().empty else np.nan,
                "lat": float(g["lat"].dropna().iloc[0]) if "lat" in g.columns and g["lat"].notna().any() else np.nan,
                "lon": float(g["lon"].dropna().iloc[0]) if "lon" in g.columns and g["lon"].notna().any() else np.nan,
                "n_rows": int(len(g)),
                "span_days": float(span_days),
                "pm25_valid": int(g["pm25"].notna().sum()) if "pm25" in g.columns else 0,
                "pm10_valid": int(g["pm10"].notna().sum()) if "pm10" in g.columns else 0,
                "missing_ratio": float(g[["pm25", "pm10"]].isna().mean().mean()) if {"pm25", "pm10"}.issubset(g.columns) else np.nan,
                "scope_level": g["scope_level"].mode().iloc[0] if "scope_level" in g.columns and not g["scope_level"].mode().empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def select_top_stations(summary: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if summary.empty:
        return summary
    keep = summary["span_days"] >= cfg.min_history_days
    keep &= summary["missing_ratio"].fillna(1.0) <= cfg.max_missing_ratio
    keep &= (summary["pm25_valid"] >= cfg.min_valid_pm25_points) | (summary["pm10_valid"] >= cfg.min_valid_pm10_points)
    out = summary[keep].copy()
    if out.empty:
        return out
    out = out.assign(valid_pm_total=out["pm25_valid"].fillna(0) + out["pm10_valid"].fillna(0))
    out = out.sort_values(["valid_pm_total", "pm25_valid", "pm10_valid", "span_days"], ascending=False)
    return out.head(cfg.max_locations_per_scope).reset_index(drop=True)


def trim_dataset_for_fast_mode(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    summary = station_quality_summary(df)
    if not summary.empty:
        summary = summary.assign(valid_pm_total=summary["pm25_valid"].fillna(0) + summary["pm10_valid"].fillna(0))
        keep_ids = (
            summary.sort_values(["valid_pm_total", "span_days"], ascending=False)
            .head(cfg.max_locations_per_scope)["station_id"]
            .astype(str)
            .tolist()
        )
        df = df[df["station_id"].astype(str).isin(keep_ids)].copy()
    if cfg.max_history_days_to_keep > 0 and "timestamp" in df.columns:
        cutoff = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").max() - pd.Timedelta(days=cfg.max_history_days_to_keep)
        df = df[pd.to_datetime(df["timestamp"], utc=True, errors="coerce") >= cutoff].copy()
    if cfg.max_rows_per_station > 0:
        parts = []
        for _, g in df.sort_values(["station_id", "timestamp"]).groupby("station_id", sort=False):
            parts.append(g.tail(cfg.max_rows_per_station))
        df = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()
    return df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)


def build_extended_global_config(cfg: Config) -> Config:
    extended_cfg = copy.deepcopy(cfg)
    extended_cfg.scope = "global"
    extended_cfg.fast_mode = False
    extended_cfg.lookback_days = max(cfg.lookback_days, 365)
    extended_cfg.max_scope_search_minutes = 8.0
    extended_cfg.max_archive_files_to_inspect_per_scope = 120
    extended_cfg.max_download_files_per_scope = 80
    extended_cfg.max_locations_per_scope = max(cfg.max_locations_per_scope, 8)
    extended_cfg.min_history_days = max(cfg.min_history_days, 60)
    extended_cfg.min_valid_pm25_points = max(cfg.min_valid_pm25_points, 200)
    extended_cfg.min_valid_pm10_points = max(cfg.min_valid_pm10_points, 200)
    return extended_cfg


def scope_sufficiency_summary(raw: pd.DataFrame, summary: pd.DataFrame, scope_level: str, cfg: Optional[Config] = None) -> Dict[str, Any]:
    if raw.empty or summary.empty:
        return {
            "scope_level": scope_level,
            "station_count": 0,
            "date_min": None,
            "date_max": None,
            "span_days": 0.0,
            "pm25_valid_rows": 0,
            "pm10_valid_rows": 0,
            "missing_ratio": np.nan,
            "rejection_reason": "no_usable_data",
        }
    date_min = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce").min()
    date_max = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce").max()
    span_days = float((date_max - date_min).total_seconds() / 86400.0) if pd.notna(date_min) and pd.notna(date_max) else 0.0
    pm25_valid_rows = int(raw["pm25"].notna().sum()) if "pm25" in raw.columns else 0
    pm10_valid_rows = int(raw["pm10"].notna().sum()) if "pm10" in raw.columns else 0
    missing_ratio = float(raw[["pm25", "pm10"]].isna().mean().mean()) if {"pm25", "pm10"}.issubset(raw.columns) else np.nan
    station_count = int(summary["station_id"].nunique())
    min_station_count = 5 if cfg is None else min(5, max(2, cfg.max_locations_per_scope))
    min_span_days = 60 if cfg is None else max(30, cfg.min_history_days)
    min_valid_rows = 1500 if cfg is None else max(600, (cfg.min_valid_pm25_points + cfg.min_valid_pm10_points) * max(1, min_station_count // 2))
    if station_count < min_station_count:
        reason = f"too_few_stations_{station_count}"
    elif span_days < min_span_days:
        reason = f"insufficient_span_{span_days:.1f}d"
    elif (pm25_valid_rows + pm10_valid_rows) < min_valid_rows:
        reason = "insufficient_valid_pm_rows"
    else:
        reason = "passed"
    return {
        "scope_level": scope_level,
        "station_count": station_count,
        "date_min": date_min.isoformat() if pd.notna(date_min) else None,
        "date_max": date_max.isoformat() if pd.notna(date_max) else None,
        "span_days": span_days,
        "pm25_valid_rows": pm25_valid_rows,
        "pm10_valid_rows": pm10_valid_rows,
        "missing_ratio": missing_ratio,
        "rejection_reason": reason,
    }


def build_dataset_for_scope(cfg: Config, scope_level: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    index = inspect_archive_locations(cfg)
    if index.empty:
        raise RuntimeError("No OpenAQ archive locations discovered. Cannot train.")
    scoped = infer_location_scope(index, scope_level)
    if scoped.empty:
        LOGGER.warning(f"No archive locations matched scope level={scope_level}")
        return pd.DataFrame(), pd.DataFrame(), []
    if cfg.max_archive_files_to_inspect_per_scope > 0:
        scoped = scoped.head(cfg.max_archive_files_to_inspect_per_scope).reset_index(drop=True)

    start_ts = parse_date(cfg.start_date)
    end_ts = parse_date(cfg.end_date)
    if end_ts is None:
        end_ts = pd.Timestamp.now(tz="UTC")
    if start_ts is None:
        start_ts = end_ts - pd.Timedelta(days=cfg.lookback_days)
    scope_started_at = time.time()

    candidate_rows = []
    for _, row in scoped.iterrows():
        if cfg.max_scope_search_minutes > 0 and (time.time() - scope_started_at) / 60.0 > cfg.max_scope_search_minutes:
            LOGGER.info(f"Stopping discovery early for {scope_level}: scope search budget reached.")
            break
        location_id = str(row["location_id"])
        try:
            keys = list_location_keys_in_window(location_id, start_ts, end_ts, cfg)
            candidate_rows.append({**row.to_dict(), "n_keys_window": len(keys), "first_key": keys[0] if keys else None, "last_key": keys[-1] if keys else None})
            PROGRESS.tick("archive_inspection", f"scope={scope_level} station={location_id}")
        except Exception as exc:
            LOGGER.warning(f"Key listing failed for location {location_id}: {exc}")
    cand = pd.DataFrame(candidate_rows)
    if cand.empty:
        return pd.DataFrame(), pd.DataFrame(), []

    cand = cand[(cand["n_keys_window"] > 0)].copy()
    if cand.empty:
        return pd.DataFrame(), pd.DataFrame(), []
    cand = cand.sort_values(["n_keys_window", "span_days", "sample_pm25", "sample_pm10"], ascending=False)
    cand = cand.head(cfg.max_locations_per_scope).reset_index(drop=True)

    frames: List[pd.DataFrame] = []
    download_logs: List[str] = []
    downloaded_files = 0
    for _, row in cand.iterrows():
        if cfg.max_download_files_per_scope > 0 and downloaded_files >= cfg.max_download_files_per_scope:
            LOGGER.info(f"Reached download cap for {scope_level}: {cfg.max_download_files_per_scope} files.")
            break
        if cfg.max_scope_search_minutes > 0 and (time.time() - scope_started_at) / 60.0 > cfg.max_scope_search_minutes:
            LOGGER.info(f"Stopping downloads early for {scope_level}: scope search budget reached.")
            break
        location_id = str(row["location_id"])
        try:
            keys = list_location_keys_in_window(location_id, start_ts, end_ts, cfg)
            if not keys:
                continue
            remaining_budget = max(0, cfg.max_download_files_per_scope - downloaded_files) if cfg.max_download_files_per_scope > 0 else len(keys)
            keys = keys[-remaining_budget:] if cfg.max_download_files_per_scope > 0 else keys
            files = download_location_measurements(location_id, keys, cfg.raw_dir)
            downloaded_files += len(keys)
            PROGRESS.tick("file_download", f"scope={scope_level} station={location_id} files={len(keys)}")
            for df in files:
                if df.empty:
                    continue
                wide = narrow_to_wide_hourly(df, scope_level, row)
                if not wide.empty:
                    frames.append(wide)
                    PROGRESS.tick("raw_parsing", f"scope={scope_level} station={location_id} rows={len(wide)}")
            if frames and not cfg.fast_mode:
                partial_raw = pd.concat(frames, ignore_index=True)
                partial_raw["timestamp"] = pd.to_datetime(partial_raw["timestamp"], utc=True, errors="coerce")
                partial_raw = partial_raw.dropna(subset=["timestamp"]).sort_values(["station_id", "timestamp"]).drop_duplicates(["station_id", "timestamp"], keep="last")
                partial_summary = station_quality_summary(partial_raw)
                partial_filtered = select_top_stations(partial_summary, cfg)
                if not partial_filtered.empty:
                    partial_keep_ids = set(partial_filtered["station_id"].astype(str))
                    partial_trainable = partial_raw[partial_raw["station_id"].astype(str).isin(partial_keep_ids)].reset_index(drop=True)
                    partial_metrics = scope_sufficiency_summary(partial_trainable, station_quality_summary(partial_trainable), scope_level, cfg)
                    if partial_metrics["rejection_reason"] == "passed":
                        LOGGER.info(f"Stopping extended search early for {scope_level}: meaningful coverage reached.")
                        break
            download_logs.append(f"{location_id}: {len(keys)} files")
        except Exception as exc:
            download_logs.append(f"{location_id}: failed ({exc})")

    if not frames:
        return pd.DataFrame(), pd.DataFrame(), download_logs

    raw = pd.concat(frames, ignore_index=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    raw = raw.dropna(subset=["timestamp"])
    raw = raw.sort_values(["station_id", "timestamp"]).drop_duplicates(["station_id", "timestamp"], keep="last")
    summary = station_quality_summary(raw)
    return raw.reset_index(drop=True), summary, download_logs


# =============================================================================
# 6) Open-Meteo covariates
# =============================================================================


def _open_meteo_batch_request(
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
    resp = requests.get(url, params=params, timeout=180)
    resp.raise_for_status()
    payload = resp.json()
    items = payload if isinstance(payload, list) else [payload]
    frames: List[pd.DataFrame] = []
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


def fetch_open_meteo_weather(
    stations: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    batch_size: int = 8,
    use_historical_forecast: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    if stations.empty or "lat" not in stations.columns or "lon" not in stations.columns:
        return pd.DataFrame(), ["weather skipped: no coordinates"]
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast" if use_historical_forecast else "https://archive-api.open-meteo.com/v1/archive"
    hourly_vars = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure", "cloud_cover", "wind_speed_10m", "wind_direction_10m"]
    uniq = stations[["station_id", "lat", "lon"]].dropna().drop_duplicates()
    logs: List[str] = []
    frames: List[pd.DataFrame] = []
    for i in range(0, len(uniq), max(1, batch_size)):
        batch = uniq.iloc[i : i + batch_size]
        try:
            frame = _open_meteo_batch_request(url, batch["lat"].tolist(), batch["lon"].tolist(), start_date, end_date, hourly_vars)
            if frame.empty:
                logs.append(f"weather batch {i // batch_size + 1}: no rows")
                continue
            frame = frame.rename(
                columns={
                    "temperature_2m": "temperature",
                    "relative_humidity_2m": "humidity",
                    "surface_pressure": "pressure",
                    "wind_speed_10m": "wind_speed",
                    "wind_direction_10m": "wind_direction",
                }
            )
            merged = frame.merge(batch, on=["lat", "lon"], how="left")
            merged["source"] = "open_meteo_weather"
            frames.append(merged)
            logs.append(f"weather batch {i // batch_size + 1}: {len(batch)} stations")
        except Exception as exc:
            logs.append(f"weather batch failed: {exc}")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), logs


def fetch_open_meteo_air_quality(
    stations: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    batch_size: int = 8,
) -> Tuple[pd.DataFrame, List[str]]:
    if stations.empty or "lat" not in stations.columns or "lon" not in stations.columns:
        return pd.DataFrame(), ["air-quality skipped: no coordinates"]
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    hourly_vars = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "aerosol_optical_depth", "dust"]
    uniq = stations[["station_id", "lat", "lon"]].dropna().drop_duplicates()
    logs: List[str] = []
    frames: List[pd.DataFrame] = []
    for i in range(0, len(uniq), max(1, batch_size)):
        batch = uniq.iloc[i : i + batch_size]
        try:
            frame = _open_meteo_batch_request(url, batch["lat"].tolist(), batch["lon"].tolist(), start_date, end_date, hourly_vars)
            if frame.empty:
                logs.append(f"aq batch {i // batch_size + 1}: no rows")
                continue
            frame = frame.rename(
                columns={
                    "pm2_5": "ext_pm25",
                    "pm10": "ext_pm10",
                    "nitrogen_dioxide": "ext_no2",
                    "ozone": "ext_o3",
                    "aerosol_optical_depth": "ext_aod",
                    "dust": "ext_dust",
                }
            )
            merged = frame.merge(batch, on=["lat", "lon"], how="left")
            merged["source"] = "open_meteo_aq"
            frames.append(merged)
            logs.append(f"aq batch {i // batch_size + 1}: {len(batch)} stations")
        except Exception as exc:
            logs.append(f"aq batch failed: {exc}")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), logs


def attach_covariates(base: pd.DataFrame, weather_df: pd.DataFrame, aq_df: pd.DataFrame) -> pd.DataFrame:
    df = base.copy()
    for cov in [weather_df, aq_df]:
        if cov is None or cov.empty:
            continue
        cov = cov.copy()
        cov["timestamp"] = pd.to_datetime(cov["timestamp"], utc=True, errors="coerce")
        if "station_id" not in cov.columns:
            continue
        keep_cols = [c for c in cov.columns if c not in {"source"}]
        df = df.merge(cov[keep_cols], on=["timestamp", "station_id", "lat", "lon"], how="left", suffixes=("", "_cov"))
    return df


# =============================================================================
# 7) Cleaning / preprocessing / features / targets
# =============================================================================


def build_hourly_station_grid(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    frames: List[pd.DataFrame] = []
    for sid, g in df.groupby("station_id", sort=False):
        g = g.sort_values("timestamp").copy()
        idx = pd.date_range(g["timestamp"].min().floor("h"), g["timestamp"].max().ceil("h"), freq="h", tz="UTC")
        g = g.set_index("timestamp").reindex(idx)
        g.index.name = "timestamp"
        g["station_id"] = sid
        for c in ["station_name", "city", "country", "lat", "lon", "station_type", "scope_level"]:
            if c in g.columns:
                g[c] = g[c].ffill().bfill()
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)


def filter_stations_by_sufficiency(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary = station_quality_summary(df)
    if summary.empty:
        return df.iloc[0:0].copy(), summary
    keep = summary["span_days"] >= cfg.min_history_days
    keep &= summary["missing_ratio"].fillna(1.0) <= cfg.max_missing_ratio
    keep &= summary["pm25_valid"] >= cfg.min_valid_pm25_points
    keep &= summary["pm10_valid"] >= cfg.min_valid_pm10_points
    keep_ids = set(summary.loc[keep, "station_id"].astype(str))
    filtered = df[df["station_id"].astype(str).isin(keep_ids)].copy()
    return filtered.reset_index(drop=True), summary.sort_values(["span_days", "n_rows"], ascending=False).reset_index(drop=True)


def preprocess_base_dataset(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    df = coerce_schema(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values(["station_id", "timestamp"]).drop_duplicates(["station_id", "timestamp"], keep="last")
    return df.reset_index(drop=True)


def add_short_gap_feature_interpolation(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = []
    feature_cols = [
        "temperature",
        "humidity",
        "precipitation",
        "pressure",
        "cloud_cover",
        "wind_speed",
        "wind_direction",
        "ext_pm25",
        "ext_pm10",
        "ext_no2",
        "ext_o3",
        "ext_aod",
        "ext_dust",
        "no2",
        "no",
        "co",
        "so2",
        "o3",
    ]
    for _, g in df.groupby("station_id", sort=False):
        g = g.sort_values("timestamp").copy()
        for c in feature_cols:
            if c in g.columns:
                g[c] = g[c].interpolate(limit=2, limit_direction="both")
                g[c] = g[c].ffill(limit=2).bfill(limit=2)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["hour"] = ts.dt.hour.astype("Int64")
    df["day_of_week"] = ts.dt.dayofweek.astype("Int64")
    df["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(int)
    df["month"] = ts.dt.month.astype("Int64")
    df["season"] = ts.dt.month.map(lambda x: season_from_month(int(x)) if pd.notna(x) else np.nan).astype("Int64")
    return df


def build_station_static_features(df: pd.DataFrame) -> pd.DataFrame:
    base_cols = ["station_id", "station_name", "city", "country", "lat", "lon", "station_type", "scope_level"]
    static = df[base_cols].drop_duplicates("station_id").copy()
    return df.merge(static, on="station_id", how="left", suffixes=("", "_static"))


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


def _station_feature_transform(g: pd.DataFrame) -> pd.DataFrame:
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
    frames = [_station_feature_transform(g) for _, g in df.groupby("station_id", sort=False)]
    out = pd.concat(frames, ignore_index=True)
    if "wind_direction" in out.columns:
        rad = np.deg2rad(out["wind_direction"].astype(float))
        out["wind_dir_sin"] = np.sin(rad)
        out["wind_dir_cos"] = np.cos(rad)
    else:
        out["wind_dir_sin"] = np.nan
        out["wind_dir_cos"] = np.nan
    for c in ["temperature", "humidity", "precipitation", "pressure", "cloud_cover", "wind_speed", "wind_direction", "ext_pm25", "ext_pm10", "ext_no2", "ext_o3", "ext_aod", "ext_dust", "elevation"]:
        if c not in out.columns:
            out[c] = np.nan
    return out


def generate_targets(df: pd.DataFrame, horizons: Sequence[int]) -> pd.DataFrame:
    out = df.copy()
    for pollutant in ["pm25", "pm10"]:
        if pollutant not in out.columns:
            continue
        for h in horizons:
            out[f"{pollutant}_h{int(h)}"] = out.groupby("station_id")[pollutant].shift(-int(h))
    return out


# =============================================================================
# 8) CV / metrics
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
    if idx.empty:
        return []
    start_ts = idx.min()
    end_ts = idx.max()
    val_start = start_ts + pd.Timedelta(days=cfg.warmup_days)
    folds: List[Fold] = []
    for fold_id in range(cfg.folds):
        if val_start >= end_ts:
            break
        val_end = min(val_start + pd.Timedelta(days=cfg.val_window_days), end_ts + pd.Timedelta(hours=1))
        folds.append(Fold(fold_id=fold_id, train_start=start_ts, train_end=val_start, val_start=val_start, val_end=val_end))
        val_start = val_start + pd.Timedelta(days=cfg.step_days)
    return folds


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return {"mae": np.nan, "rmse": np.nan, "smape": np.nan, "r2": np.nan, "n": 0}
    yt = y_true[mask].astype(float)
    yp = y_pred[mask].astype(float)
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "smape": float(smape(yt, yp)),
        "r2": float(safe_r2(yt, yp)),
        "n": int(mask.sum()),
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


def direct_target_columns(target: str, horizons: Sequence[int]) -> List[str]:
    cols = []
    for pollutant in ["pm25", "pm10"]:
        if target in {pollutant, "both"}:
            for h in horizons:
                cols.append(f"{pollutant}_h{int(h)}")
    return cols


def baseline_predictions(df: pd.DataFrame, pollutant: str, horizon: int) -> pd.Series:
    current = df[pollutant] if pollutant in df.columns else pd.Series(np.nan, index=df.index)
    seasonal = df.get(f"{pollutant}_lag_24", pd.Series(np.nan, index=df.index))
    if horizon == 24:
        return seasonal
    return current


def metric_frame_from_predictions(
    pred_df: pd.DataFrame,
    target_col: str,
    pred_col: str,
    model_name: str,
    fold_id: int,
    pollutant: str,
    horizon: int,
) -> Dict[str, Any]:
    m = regression_metrics(pred_df[target_col].to_numpy(), pred_df[pred_col].to_numpy())
    m.update({"model": model_name, "fold": fold_id, "target": target_col, "pollutant": pollutant, "horizon": horizon})
    return m


# =============================================================================
# 9) Models
# =============================================================================


def build_model(name: str, cfg: Config) -> Any:
    if name == "ridge":
        return Ridge(alpha=1.0, random_state=cfg.random_seed)
    if name == "lasso":
        return Lasso(alpha=0.0005, max_iter=10000, random_state=cfg.random_seed)
    if name == "lightgbm":
        return LGBMRegressor(
            n_estimators=200 if cfg.fast_mode else 500,
            learning_rate=0.05 if cfg.fast_mode else 0.03,
            num_leaves=31 if cfg.fast_mode else 64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=cfg.random_seed,
            n_jobs=-1,
            verbose=-1,
        )
    if name == "catboost" and CATBOOST_AVAILABLE:
        return CatBoostRegressor(
            iterations=250 if cfg.fast_mode else 700,
            learning_rate=0.05 if cfg.fast_mode else 0.03,
            depth=6 if cfg.fast_mode else 8,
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
    raise ValueError(f"Unsupported or unavailable model: {name}")


def make_preprocessor(num_cols: List[str], cat_cols: List[str], for_linear: bool) -> ColumnTransformer:
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler() if for_linear else "passthrough")])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore") if for_linear else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)], remainder="drop")


def train_model_pipeline(name: str, X_train: pd.DataFrame, y_train: pd.Series, num_cols: List[str], cat_cols: List[str], cfg: Config) -> Pipeline:
    pre = make_preprocessor(num_cols, cat_cols, for_linear=name in {"ridge", "lasso"})
    pipe = Pipeline([("preprocess", pre), ("model", build_model(name, cfg))])
    pipe.fit(X_train, y_train)
    return pipe


def complexity_penalty(model_name: str) -> float:
    return {
        "persistence": 0.0,
        "seasonal_naive_24": 0.0,
        "ridge": 0.1,
        "lasso": 0.1,
        "lightgbm": 0.25,
        "catboost": 0.25,
        "xgboost": 0.4,
    }.get(model_name, 0.5)


def aggregate_leaderboard(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    if fold_metrics.empty:
        return fold_metrics
    return (
        fold_metrics.groupby(["model", "target", "pollutant", "horizon"], as_index=False)
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            smape_mean=("smape", "mean"),
            r2_mean=("r2", "mean"),
            n=("n", "sum"),
        )
        .sort_values(["target", "horizon", "mae_mean", "rmse_mean"])
    )


def select_winner(leaderboard: pd.DataFrame) -> pd.DataFrame:
    if leaderboard.empty:
        return leaderboard
    rows = []
    for target in leaderboard["target"].dropna().unique():
        sub = leaderboard[leaderboard["target"] == target].copy()
        piv = sub.pivot_table(index="model", columns="horizon", values="mae_mean", aggfunc="mean")
        ranks = piv.rank(axis=0, method="average")
        for model in piv.index:
            vals = piv.loc[model]
            score = 0.0
            if 24 in ranks.columns:
                score += 0.35 * float(ranks.loc[model, 24])
            if 48 in ranks.columns:
                score += 0.35 * float(ranks.loc[model, 48])
            score += 0.20 * float(np.nanmean(ranks.loc[model].values))
            score += 0.08 * float(np.nanstd(vals.values))
            score += 0.02 * complexity_penalty(model)
            rows.append(
                {
                    "target": target,
                    "model": model,
                    "selection_score": score,
                    "mae_24": float(vals.get(24, np.nan)),
                    "mae_48": float(vals.get(48, np.nan)),
                }
            )
    scores = pd.DataFrame(rows)
    if scores.empty:
        return scores
    return scores.groupby("model", as_index=False).agg(selection_score=("selection_score", "mean"), mae_24=("mae_24", "mean"), mae_48=("mae_48", "mean")).sort_values(["selection_score", "mae_24", "mae_48"])


def choose_global_winner(winner_scores: pd.DataFrame) -> str:
    if winner_scores.empty:
        return "lightgbm"
    return str(winner_scores.iloc[0]["model"])


class DirectBaselineModel:
    def __init__(self, pollutant_name: str, horizon_name: int):
        self.pollutant_name = pollutant_name
        self.horizon_name = horizon_name

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.horizon_name == 24 and f"{self.pollutant_name}_lag_24" in X.columns:
            return X[f"{self.pollutant_name}_lag_24"].to_numpy()
        if self.pollutant_name in X.columns:
            return X[self.pollutant_name].to_numpy()
        return np.full(len(X), np.nan)


def fit_final_model_for_target(df: pd.DataFrame, cfg: Config, pollutant: str, horizon: int, target_col: str, model_name: str) -> Dict[str, Any]:
    train_df = df.dropna(subset=[target_col]).copy()
    exclude = set(direct_target_columns("both", cfg.horizons)) | {"timestamp"}
    num_cols, cat_cols = infer_feature_columns(train_df, exclude)
    feature_cols = num_cols + cat_cols
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(float)
    if model_name in {"persistence", "seasonal_naive_24"}:
        model = DirectBaselineModel(pollutant, horizon)
    else:
        model = train_model_pipeline(model_name, X_train, y_train, num_cols, cat_cols, cfg)
    return {
        "model": model,
        "feature_names": feature_cols,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "target": target_col,
        "pollutant": pollutant,
        "horizon": horizon,
        "model_name": model_name,
    }


# =============================================================================
# 10) Training / evaluation loop
# =============================================================================


def train_and_evaluate_models(cfg: Config, df: pd.DataFrame) -> Dict[str, Any]:
    target_pairs: List[Tuple[str, int, str]] = []
    for pollutant in ["pm25", "pm10"]:
        if cfg.target in {pollutant, "both"} and pollutant in df.columns:
            for h in cfg.horizons:
                target_col = f"{pollutant}_h{int(h)}"
                if target_col in df.columns:
                    target_pairs.append((pollutant, int(h), target_col))
    if not target_pairs:
        raise ValueError("No trainable targets found.")

    folds = rolling_origin_splits(df, cfg)
    if not folds:
        raise ValueError("Not enough data for rolling-origin cross-validation.")

    all_fold_metrics: List[pd.DataFrame] = []
    all_oof_rows: List[pd.DataFrame] = []
    saved_fold_models: Dict[str, Dict[str, Any]] = {}
    trained_models_seen: set = set()
    training_started_at = time.time()

    model_names = ["persistence", "seasonal_naive_24", "ridge", "lightgbm"]
    if cfg.enable_lasso:
        model_names.append("lasso")
    if cfg.enable_catboost and CATBOOST_AVAILABLE:
        model_names.append("catboost")
    if cfg.enable_xgboost and XGBOOST_AVAILABLE:
        model_names.append("xgboost")

    for pollutant, horizon, target_col in target_pairs:
        for fold in folds:
            if not within_total_runtime_budget(cfg):
                LOGGER.warning("Stopping remaining CV jobs: total runtime budget reached.")
                break
            train_df = df[df["timestamp"] < fold.train_end].dropna(subset=[target_col]).copy()
            val_df = df[(df["timestamp"] >= fold.val_start) & (df["timestamp"] < fold.val_end)].dropna(subset=[target_col]).copy()
            if train_df.empty or val_df.empty:
                continue

            exclude = set(direct_target_columns("both", cfg.horizons)) | {"timestamp"}
            num_cols, cat_cols = infer_feature_columns(train_df, exclude)
            feature_cols = num_cols + cat_cols
            X_train = train_df[feature_cols].copy()
            y_train = train_df[target_col].astype(float)
            X_val = val_df[feature_cols].copy()
            y_val = val_df[target_col].astype(float)

            fold_rows = []

            baseline_map = {
                "persistence": baseline_predictions(val_df, pollutant, horizon),
                "seasonal_naive_24": val_df.get(f"{pollutant}_lag_24", pd.Series(np.nan, index=val_df.index)),
            }
            for model_name, preds in baseline_map.items():
                pred_df = pd.DataFrame({"y_true": y_val.values, "y_pred": preds.values})
                metrics = metric_frame_from_predictions(pred_df.rename(columns={"y_true": target_col, "y_pred": "prediction"}), target_col, "prediction", model_name, fold.fold_id, pollutant, horizon)
                fold_rows.append(metrics)
                trained_models_seen.add(model_name)
                PROGRESS.tick("train", f"fold={fold.fold_id} target={target_col} model={model_name}")
                all_oof_rows.append(
                    pd.DataFrame(
                        {
                            "timestamp": val_df["timestamp"].values,
                            "station_id": val_df["station_id"].values,
                            "target": target_col,
                            "pollutant": pollutant,
                            "horizon": horizon,
                            "model": model_name,
                            "fold": fold.fold_id,
                            "y_true": y_val.values,
                            "y_pred": preds.values,
                        }
                    )
                )

            for model_name in model_names[2:]:
                if model_name == "catboost" and not CATBOOST_AVAILABLE:
                    continue
                if model_name == "catboost" and cfg.fast_mode and training_runtime_minutes_since(training_started_at) > cfg.max_training_runtime_minutes * 0.6:
                    LOGGER.warning("Skipping CatBoost: training runtime budget is getting tight.")
                    continue
                if model_name not in {"persistence", "ridge", "lightgbm"} and not within_training_runtime_budget(cfg, training_started_at):
                    LOGGER.warning(f"Skipping {model_name}: training runtime budget reached.")
                    continue
                try:
                    pipe = train_model_pipeline(model_name, X_train, y_train, num_cols, cat_cols, cfg)
                    pred = pipe.predict(X_val)
                    pred_df = pd.DataFrame({target_col: y_val.values, "prediction": pred})
                    metrics = metric_frame_from_predictions(pred_df, target_col, "prediction", model_name, fold.fold_id, pollutant, horizon)
                    fold_rows.append(metrics)
                    trained_models_seen.add(model_name)
                    PROGRESS.tick("train", f"fold={fold.fold_id} target={target_col} model={model_name}")
                    all_oof_rows.append(
                        pd.DataFrame(
                            {
                                "timestamp": val_df["timestamp"].values,
                                "station_id": val_df["station_id"].values,
                                "target": target_col,
                                "pollutant": pollutant,
                                "horizon": horizon,
                                "model": model_name,
                                "fold": fold.fold_id,
                                "y_true": y_val.values,
                                "y_pred": pred,
                            }
                        )
                    )
                    if target_col not in saved_fold_models or model_name == "lightgbm":
                        saved_fold_models[target_col] = {
                            "model": pipe,
                            "feature_names": feature_cols,
                            "numeric_columns": num_cols,
                            "categorical_columns": cat_cols,
                            "target": target_col,
                            "pollutant": pollutant,
                            "horizon": horizon,
                            "model_name": model_name,
                        }
                except Exception as exc:
                    LOGGER.warning(f"{model_name} failed for {target_col} fold {fold.fold_id}: {exc}")

            if fold_rows:
                all_fold_metrics.append(pd.DataFrame(fold_rows))
        else:
            continue
        break

    fold_metrics = pd.concat(all_fold_metrics, ignore_index=True) if all_fold_metrics else pd.DataFrame()
    oof_predictions = pd.concat(all_oof_rows, ignore_index=True) if all_oof_rows else pd.DataFrame()
    if not oof_predictions.empty:
        oof_predictions["residual"] = oof_predictions["y_true"] - oof_predictions["y_pred"]
    leaderboard = aggregate_leaderboard(fold_metrics) if not fold_metrics.empty else pd.DataFrame()
    winner_scores = select_winner(leaderboard) if not leaderboard.empty else pd.DataFrame()
    return {
        "fold_metrics": fold_metrics,
        "oof_predictions": oof_predictions,
        "leaderboard": leaderboard,
        "winner_scores": winner_scores,
        "saved_fold_models": saved_fold_models,
        "trained_models": sorted(trained_models_seen),
    }


# =============================================================================
# 11) Plotting / report / bundle
# =============================================================================


def save_plot(path: Path) -> None:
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
    save_plot(cfg.artifacts_dir / "plots" / "fold_wise_mae.png")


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
    save_plot(cfg.artifacts_dir / "plots" / f"horizon_wise_mae_{target}.png")


def plot_actual_vs_forecast(oof_subset: pd.DataFrame, cfg: Config, title_suffix: str) -> None:
    if oof_subset.empty:
        return
    sample = oof_subset.sort_values("timestamp").tail(min(1000, len(oof_subset)))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(sample["timestamp"], sample["y_true"], label="actual", linewidth=1)
    ax.plot(sample["timestamp"], sample["y_pred"], label="forecast", linewidth=1)
    ax.set_title(f"Actual vs Forecast {title_suffix}")
    ax.legend()
    save_plot(cfg.artifacts_dir / "plots" / f"actual_vs_forecast_{title_suffix}.png")


def plot_residual_histogram(oof_subset: pd.DataFrame, cfg: Config, title_suffix: str) -> None:
    if oof_subset.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist((oof_subset["y_true"] - oof_subset["y_pred"]).dropna(), bins=60, alpha=0.85, color="#4c72b0")
    ax.set_title(f"Residual histogram {title_suffix}")
    save_plot(cfg.artifacts_dir / "plots" / f"residual_histogram_{title_suffix}.png")


def plot_error_vs_target_level(oof_subset: pd.DataFrame, cfg: Config, title_suffix: str) -> None:
    if oof_subset.empty:
        return
    tmp = oof_subset[["y_true", "y_pred"]].dropna().copy()
    if tmp.empty:
        return
    tmp["abs_error"] = (tmp["y_true"] - tmp["y_pred"]).abs()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(tmp["y_true"], tmp["abs_error"], alpha=0.35, s=10)
    ax.set_xlabel("Target level")
    ax.set_ylabel("Absolute error")
    ax.set_title(f"Error vs target level {title_suffix}")
    save_plot(cfg.artifacts_dir / "plots" / f"error_vs_target_level_{title_suffix}.png")


def plot_feature_importance(model_bundle: Dict[str, Any], cfg: Config, target_name: str) -> None:
    model = model_bundle.get("model")
    feature_names = model_bundle.get("feature_names", [])
    if model is None or not feature_names:
        return
    est = model
    if hasattr(model, "named_steps"):
        est = model.named_steps.get("model")
    importances = None
    if hasattr(est, "feature_importances_"):
        importances = np.asarray(est.feature_importances_).ravel()
    elif hasattr(est, "coef_"):
        importances = np.abs(np.asarray(est.coef_).ravel())
    if importances is None or len(importances) == 0:
        return
    n = min(len(importances), len(feature_names))
    order = np.argsort(importances[:n])[::-1][:30]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([feature_names[i] for i in order][::-1], importances[order][::-1])
    ax.set_title(f"Feature importance {target_name}")
    save_plot(cfg.artifacts_dir / "plots" / f"feature_importance_{target_name}.png")


@dataclass
class ModelBundle:
    target_models: Dict[str, Dict[str, Any]]
    feature_columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    target_meta: Dict[str, Any]
    winner_model_name: str
    scope_level: str
    run_info: Dict[str, Any] = field(default_factory=dict)


def load_model_bundle(model_path: str) -> ModelBundle:
    obj = joblib.load(model_path)
    if isinstance(obj, ModelBundle):
        return obj
    if isinstance(obj, dict) and "target_models" in obj:
        return ModelBundle(**obj)
    raise ValueError("Unsupported model bundle format")


def predict_with_bundle(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    df = preprocess_base_dataset(df)
    df = feature_engineer(add_calendar_features(add_short_gap_feature_interpolation(build_hourly_station_grid(df))))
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


def generate_report(
    cfg: Config,
    scope_level: str,
    station_summary: pd.DataFrame,
    leaderboard: pd.DataFrame,
    winner_scores: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    oof_predictions: pd.DataFrame,
    download_logs: List[str],
    extra_notes: List[str],
) -> str:
    lines = []
    lines.append("# OpenAQ + Open-Meteo Air Quality Forecasting Report")
    lines.append("")
    lines.append("## Data Scope")
    lines.append(f"- Used scope level: `{scope_level}`")
    lines.append(f"- Stations after filtering: {station_summary['station_id'].nunique() if not station_summary.empty else 0}")
    if not station_summary.empty:
        lines.append(f"- Date range: {oof_predictions['timestamp'].min() if not oof_predictions.empty else 'n/a'} .. {oof_predictions['timestamp'].max() if not oof_predictions.empty else 'n/a'}")
    lines.append("")
    lines.append("## Source Notes")
    lines.append("- Ground truth: OpenAQ AWS archive (public, unsigned access).")
    lines.append("- Covariates: Open-Meteo historical weather + Open-Meteo air quality.")
    lines.append("- Coverage discovery used reverse-geocoded coordinates from OpenAQ station samples to estimate country.")
    lines.append("")
    lines.append("## Download / Discovery Log")
    for msg in download_logs[:80]:
        lines.append(f"- {msg}")
    if len(download_logs) > 80:
        lines.append(f"- ... ({len(download_logs) - 80} more messages)")
    lines.append("")
    lines.append("## Leakage Safeguards")
    lines.append("- Expanding-window rolling-origin CV only.")
    lines.append("- No target imputation.")
    lines.append("- Short-gap interpolation is applied only to covariates/features.")
    lines.append("- Direct targets are created via future shifts after preprocessing.")
    lines.append("")
    lines.append("## Leaderboard")
    if leaderboard.empty:
        lines.append("- No leaderboard available.")
    else:
        lines.append("```text")
        lines.append(leaderboard.head(20).to_string(index=False))
        lines.append("```")
    lines.append("")
    lines.append("## Winner Selection")
    if winner_scores.empty:
        lines.append("- No winner could be selected.")
    else:
        lines.append("```text")
        lines.append(winner_scores.head(10).to_string(index=False))
        lines.append("```")
    lines.append("")
    lines.append("## Fold Metrics")
    if not fold_metrics.empty:
        lines.append(f"- Fold rows: {len(fold_metrics)}")
        lines.append(f"- Mean MAE: {fold_metrics['mae'].mean():.4f}")
        lines.append(f"- Mean RMSE: {fold_metrics['rmse'].mean():.4f}")
    lines.append("")
    lines.append("## Notes")
    for note in extra_notes:
        lines.append(f"- {note}")
    lines.append("")
    lines.append("## Limitations")
    lines.append("- Kazakhstan-only OpenAQ coverage may be sparse; the script widens to Central Asia or global OpenAQ archive automatically.")
    lines.append("- Open-Meteo features are exogenous covariates and not targets.")
    lines.append("- Country labels are approximate and inferred from station coordinates for archive selection.")
    return "\n".join(lines)


# =============================================================================
# 12) Pipeline orchestration
# =============================================================================


def choose_scope_and_build(cfg: Config) -> Tuple[str, pd.DataFrame, pd.DataFrame, List[str]]:
    scope_candidates = scope_order(cfg.scope if cfg.scope != "auto" else "auto", fast_mode=cfg.fast_mode)
    all_notes: List[str] = []
    audit_rows: List[Dict[str, Any]] = []
    for scope_level in scope_candidates:
        if not within_total_runtime_budget(cfg):
            break
        LOGGER.info(f"Trying OpenAQ scope: {scope_level}")
        PROGRESS.tick("scope_discovery", f"scope={scope_level} pass=fast")
        raw, station_summary, logs = build_dataset_for_scope(cfg, scope_level)
        all_notes.extend([f"[{scope_level}] {msg}" for msg in logs])
        if raw.empty or station_summary.empty:
            LOGGER.info(f"Scope {scope_level} yielded no usable stations.")
            audit_rows.append(
                {
                    "search_pass": "fast",
                    "scope_level": scope_level,
                    "chosen": False,
                    "station_count": 0,
                    "date_min": None,
                    "date_max": None,
                    "span_days": 0.0,
                    "pm25_valid_rows": 0,
                    "pm10_valid_rows": 0,
                    "missing_ratio": np.nan,
                    "rejection_reason": "no_usable_data",
                }
            )
            continue
        filtered_summary = select_top_stations(station_summary, cfg)
        if filtered_summary.empty:
            LOGGER.info(f"Scope {scope_level} has stations, but not enough history after filtering.")
            audit_rows.append(
                {
                    **scope_sufficiency_summary(raw, station_summary, scope_level, cfg),
                    "search_pass": "fast",
                    "chosen": False,
                }
            )
            continue
        keep_ids = set(filtered_summary["station_id"].astype(str))
        raw = raw[raw["station_id"].astype(str).isin(keep_ids)].reset_index(drop=True)
        scope_summary = station_quality_summary(raw)
        metrics = scope_sufficiency_summary(raw, scope_summary, scope_level, cfg)
        audit_rows.append({**metrics, "search_pass": "fast", "chosen": metrics["rejection_reason"] == "passed"})
        if raw.empty:
            continue
        if metrics["rejection_reason"] != "passed":
            LOGGER.info(f"Scope {scope_level} rejected: {metrics['rejection_reason']}")
            continue
        audit_df = pd.DataFrame(audit_rows)
        audit_df.to_csv(cfg.artifacts_dir / "data_scope_audit.csv", index=False)
        return scope_level, raw, filtered_summary, all_notes
    if cfg.fast_mode and cfg.scope in {"auto", "global"} and within_total_runtime_budget(cfg):
        extended_cfg = build_extended_global_config(cfg)
        scope_level = "global"
        LOGGER.info("Trying OpenAQ scope: global (extended pass)")
        PROGRESS.tick("scope_discovery", "scope=global pass=extended")
        raw, station_summary, logs = build_dataset_for_scope(extended_cfg, scope_level)
        all_notes.extend([f"[global:extended] {msg}" for msg in logs])
        if raw.empty or station_summary.empty:
            audit_rows.append(
                {
                    "search_pass": "extended_global",
                    "scope_level": "global",
                    "chosen": False,
                    "station_count": 0,
                    "date_min": None,
                    "date_max": None,
                    "span_days": 0.0,
                    "pm25_valid_rows": 0,
                    "pm10_valid_rows": 0,
                    "missing_ratio": np.nan,
                    "rejection_reason": "no_usable_data",
                }
            )
        else:
            filtered_summary = select_top_stations(station_summary, extended_cfg)
            if filtered_summary.empty:
                audit_rows.append(
                    {
                        **scope_sufficiency_summary(raw, station_summary, scope_level, extended_cfg),
                        "search_pass": "extended_global",
                        "chosen": False,
                    }
                )
            else:
                keep_ids = set(filtered_summary["station_id"].astype(str))
                raw = raw[raw["station_id"].astype(str).isin(keep_ids)].reset_index(drop=True)
                scope_summary = station_quality_summary(raw)
                metrics = scope_sufficiency_summary(raw, scope_summary, scope_level, extended_cfg)
                audit_rows.append({**metrics, "search_pass": "extended_global", "chosen": metrics["rejection_reason"] == "passed"})
                audit_df = pd.DataFrame(audit_rows)
                audit_df.to_csv(cfg.artifacts_dir / "data_scope_audit.csv", index=False)
                if metrics["rejection_reason"] == "passed":
                    return "global", raw, filtered_summary, all_notes
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(cfg.artifacts_dir / "data_scope_audit.csv", index=False)
    raise RuntimeError("Open-only dataset coverage is insufficient for a meaningful supervised benchmark.")


def fit_and_save_models(cfg: Config, scope_level: str, df: pd.DataFrame, station_summary: pd.DataFrame, download_logs: List[str]) -> Dict[str, Any]:
    cfg.ensure_dirs()
    df = preprocess_base_dataset(df)
    PROGRESS.tick("preprocessing", "step=preprocess_base_dataset")
    if cfg.fast_mode:
        df = trim_dataset_for_fast_mode(df, cfg)
        PROGRESS.tick("preprocessing", "step=trim_dataset_for_fast_mode")
    df = build_hourly_station_grid(df)
    PROGRESS.tick("preprocessing", "step=build_hourly_station_grid")
    df = add_short_gap_feature_interpolation(df)
    PROGRESS.tick("preprocessing", "step=short_gap_interpolation")
    df = add_calendar_features(df)
    PROGRESS.tick("feature_engineering", "step=calendar_features")
    stations = df[["station_id", "lat", "lon"]].drop_duplicates().copy()
    start_ts = pd.to_datetime(df["timestamp"].min(), utc=True)
    end_ts = pd.to_datetime(df["timestamp"].max(), utc=True)
    weather_df, weather_logs = fetch_open_meteo_weather(stations, start_ts, end_ts, use_historical_forecast=cfg.use_historical_forecast_weather)
    PROGRESS.tick("weather_enrichment", f"stations={len(stations)}")
    aq_df, aq_logs = fetch_open_meteo_air_quality(stations, start_ts, end_ts)
    PROGRESS.tick("aq_enrichment", f"stations={len(stations)}")
    download_logs.extend(weather_logs + aq_logs)
    df = attach_covariates(df, weather_df, aq_df)
    PROGRESS.tick("preprocessing", "step=attach_covariates")
    df = feature_engineer(df)
    PROGRESS.tick("feature_engineering", "step=feature_engineer")
    df = generate_targets(df, cfg.horizons)
    PROGRESS.tick("target_generation", f"horizons={','.join(map(str, cfg.horizons))}")
    target_cols = direct_target_columns(cfg.target, cfg.horizons)
    df = df.dropna(subset=target_cols, how="all").reset_index(drop=True)
    df.to_parquet(cfg.processed_dataset_path, index=False)
    station_summary.to_csv(cfg.station_summary_path, index=False)

    results = train_and_evaluate_models(cfg, df)
    fold_metrics = results["fold_metrics"]
    oof_predictions = results["oof_predictions"]
    leaderboard = results["leaderboard"]
    winner_scores = results["winner_scores"]
    trained_models = results.get("trained_models", [])
    global_winner = choose_global_winner(winner_scores)
    if "lightgbm" in set(winner_scores["model"]) if not winner_scores.empty else False:
        lightgbm_row = winner_scores[winner_scores["model"] == "lightgbm"].iloc[0]
        best_row = winner_scores.iloc[0]
        if float(lightgbm_row["selection_score"]) <= float(best_row["selection_score"]) + 0.15:
            global_winner = "lightgbm"
            LOGGER.info("LightGBM is within tie threshold; preferring deployable winner LightGBM.")

    final_models: Dict[str, Dict[str, Any]] = {}
    for pollutant, horizon, target_col in [(p, h, f"{p}_h{h}") for p in ["pm25", "pm10"] if cfg.target in {p, "both"} for h in cfg.horizons]:
        if target_col not in df.columns:
            continue
        try:
            final_models[target_col] = fit_final_model_for_target(df, cfg, pollutant, horizon, target_col, global_winner)
            PROGRESS.tick("final_fit", f"target={target_col} model={global_winner}")
        except Exception as exc:
            LOGGER.warning(f"Final fit failed for {target_col}: {exc}")

    # Save models
    for target_col, bundle in final_models.items():
        path = cfg.artifacts_dir / "models" / f"{target_col}_{bundle['model_name']}.joblib"
        joblib.dump(bundle, path)

    bundle = ModelBundle(
        target_models=final_models,
        feature_columns=sorted({c for b in final_models.values() for c in b["feature_names"]}),
        numeric_columns=sorted({c for b in final_models.values() for c in b["numeric_columns"]}),
        categorical_columns=sorted({c for b in final_models.values() for c in b["categorical_columns"]}),
        target_meta={k: {"pollutant": v["pollutant"], "horizon": v["horizon"], "model_name": v["model_name"]} for k, v in final_models.items()},
        winner_model_name=global_winner,
        scope_level=scope_level,
        run_info={"scope_level": scope_level, "station_count": int(df["station_id"].nunique()), "date_min": str(df["timestamp"].min()), "date_max": str(df["timestamp"].max())},
    )
    joblib.dump(bundle, cfg.best_bundle_path)

    # Save tables
    fold_metrics.to_csv(cfg.fold_metrics_path, index=False)
    leaderboard.to_csv(cfg.leaderboard_path, index=False)
    oof_predictions.to_csv(cfg.oof_path, index=False)
    PROGRESS.tick("leaderboard", "step=save_tables")

    # Plots
    if not fold_metrics.empty and within_total_runtime_budget(cfg):
        plot_fold_metrics(fold_metrics, cfg)
        PROGRESS.tick("reporting", "plot=fold_wise_mae")
    if not leaderboard.empty and within_total_runtime_budget(cfg):
        target = str(leaderboard["target"].dropna().iloc[0])
        plot_horizon_metrics(leaderboard, cfg, target)
        PROGRESS.tick("reporting", f"plot=horizon_wise_mae target={target}")
    oof_subset = pd.DataFrame()
    if not oof_predictions.empty and within_total_runtime_budget(cfg):
        preferred_target = "pm25_h24" if "pm25_h24" in set(oof_predictions["target"]) else oof_predictions["target"].iloc[0]
        preferred_model = global_winner
        oof_subset = oof_predictions[(oof_predictions["target"] == preferred_target) & (oof_predictions["model"] == preferred_model)]
        if oof_subset.empty:
            oof_subset = oof_predictions[oof_predictions["target"] == preferred_target]
        plot_actual_vs_forecast(oof_subset, cfg, f"{preferred_target}_{preferred_model}")
        plot_residual_histogram(oof_subset, cfg, f"{preferred_target}_{preferred_model}")
        PROGRESS.tick("reporting", f"plot=actual_vs_forecast target={preferred_target}")
    if not oof_subset.empty and within_total_runtime_budget(cfg):
        plot_error_vs_target_level(oof_subset, cfg, f"{preferred_target}_{preferred_model}")
        PROGRESS.tick("reporting", f"plot=error_diagnostics target={preferred_target}")
    if final_models and within_total_runtime_budget(cfg):
        tree_candidate = final_models.get("pm25_h24") or next(iter(final_models.values()))
        plot_feature_importance(tree_candidate, cfg, tree_candidate["target"])
        PROGRESS.tick("reporting", f"plot=feature_importance target={tree_candidate['target']}")

    report = generate_report(cfg, scope_level, station_summary, leaderboard, winner_scores, fold_metrics, oof_predictions, download_logs, [f"Global winner: {global_winner}"])
    cfg.report_path.write_text(report, encoding="utf-8")
    PROGRESS.tick("reporting", "step=report")

    return {
        "scope_level": scope_level,
        "station_count": int(df["station_id"].nunique()),
        "date_min": str(df["timestamp"].min()),
        "date_max": str(df["timestamp"].max()),
        "winner_model": global_winner,
        "bundle_path": str(cfg.best_bundle_path),
        "trained_models": trained_models,
    }


def predict_pipeline(cfg: Config) -> None:
    if not cfg.model_path:
        raise ValueError("--model-path is required for predict mode.")
    bundle = load_model_bundle(cfg.model_path)
    if not cfg.input_file:
        raise ValueError("Provide --input-file for predict mode.")
    df = safe_read_file(cfg.input_file)
    preds = predict_with_bundle(bundle, df)
    out_path = cfg.artifacts_dir / "predictions" / f"predictions_{int(time.time())}.csv"
    preds.to_csv(out_path, index=False)
    LOGGER.info(f"Saved predictions to {out_path}")


# =============================================================================
# 13) CLI
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenAQ AWS archive + Open-Meteo air quality forecasting")
    parser.add_argument("--task", choices=["train", "predict"], default="train")
    parser.add_argument("--scope", choices=["auto", "kazakhstan", "central_asia", "broader_region", "global"], default="auto")
    parser.add_argument("--target", choices=["pm25", "pm10", "both"], default="both")
    parser.add_argument("--horizons", nargs="+", type=int, default=[24, 48])
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--fast-mode", dest="fast_mode", action="store_true", default=True)
    parser.add_argument("--no-fast-mode", dest="fast_mode", action="store_false")
    parser.add_argument("--max-locations-per-scope", type=int, default=8)
    parser.add_argument("--max-stations-after-filter", type=int, default=8)
    parser.add_argument("--discovery-sample-locations", type=int, default=90)
    parser.add_argument("--manifest-key-limit", type=int, default=30)
    parser.add_argument("--lookback-days", type=int, default=120)
    parser.add_argument("--max-history-days-to-keep", type=int, default=120)
    parser.add_argument("--max-scope-search-minutes", type=float, default=2.0)
    parser.add_argument("--max-archive-files-per-scope", type=int, default=30)
    parser.add_argument("--max-download-files-per-scope", type=int, default=20)
    parser.add_argument("--max-total-runtime-minutes", type=float, default=12.0)
    parser.add_argument("--max-training-runtime-minutes", type=float, default=8.0)
    parser.add_argument("--warmup-days", type=int, default=60)
    parser.add_argument("--val-window-days", type=int, default=14)
    parser.add_argument("--step-days", type=int, default=14)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--min-history-days", type=int, default=30)
    parser.add_argument("--max-missing-ratio", type=float, default=0.55)
    parser.add_argument("--min-valid-pm25-points", type=int, default=150)
    parser.add_argument("--min-valid-pm10-points", type=int, default=150)
    parser.add_argument("--use-historical-forecast-weather", action="store_true")
    parser.add_argument("--enable-lasso", action="store_true")
    parser.add_argument("--enable-xgboost", action="store_true")
    parser.add_argument("--enable-catboost", dest="enable_catboost", action="store_true", default=True)
    parser.add_argument("--disable-catboost", dest="enable_catboost", action="store_false")
    parser.add_argument("--enable-nhits", action="store_true")
    parser.add_argument("--input-file", type=str, default=None)
    parser.add_argument("--input-ground", type=str, default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    return Config(
        mode="auto",
        target=args.target,
        horizons=args.horizons,
        start_date=args.start_date,
        end_date=args.end_date,
        artifacts_dir=Path(args.artifacts_dir),
        raw_dir=Path(args.raw_dir),
        scope=args.scope,
        max_locations_per_scope=args.max_stations_after_filter,
        discovery_sample_locations=args.discovery_sample_locations,
        manifest_key_limit=args.manifest_key_limit,
        lookback_days=args.lookback_days,
        warmup_days=args.warmup_days,
        val_window_days=args.val_window_days,
        step_days=args.step_days,
        folds=args.folds,
        min_history_days=args.min_history_days,
        max_missing_ratio=args.max_missing_ratio,
        min_valid_pm25_points=args.min_valid_pm25_points,
        min_valid_pm10_points=args.min_valid_pm10_points,
        use_historical_forecast_weather=args.use_historical_forecast_weather,
        fast_mode=args.fast_mode,
        max_scope_search_minutes=args.max_scope_search_minutes,
        max_archive_files_to_inspect_per_scope=args.max_archive_files_per_scope,
        max_download_files_per_scope=args.max_download_files_per_scope,
        max_history_days_to_keep=args.max_history_days_to_keep,
        max_total_runtime_minutes=args.max_total_runtime_minutes,
        max_training_runtime_minutes=args.max_training_runtime_minutes,
        enable_lasso=args.enable_lasso,
        enable_xgboost=args.enable_xgboost,
        enable_catboost=args.enable_catboost,
        enable_nhits=args.enable_nhits,
        verbose=args.verbose,
        input_file=args.input_file,
        model_path=args.model_path,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    global RUN_STARTED_AT
    RUN_STARTED_AT = time.time()
    args = parse_args(argv)
    cfg = build_config(args)
    global LOGGER
    LOGGER = setup_logging(cfg.verbose)
    set_seed(cfg.random_seed)
    cfg.ensure_dirs()
    PROGRESS.start(80 if cfg.fast_mode else 160)
    if args.task == "predict":
        if not args.input_file:
            raise ValueError("--input-file is required for predict task.")
        if not args.model_path:
            raise ValueError("--model-path is required for predict task.")
        predict_pipeline(cfg)
        return

    try:
        scope_level, raw, station_summary, download_logs = choose_scope_and_build(cfg)
    except RuntimeError as exc:
        failure_message = "Open-only dataset coverage is insufficient for a meaningful supervised benchmark."
        cfg.report_path.write_text(
            "\n".join(
                [
                    "# OpenAQ + Open-Meteo Air Quality Forecasting Report",
                    "",
                    "## Status",
                    failure_message,
                    "",
                    "## Recommendation",
                    "- Switch to `--mode user_csv` for supervised training with your own ground truth file.",
                    "- Or use `--mode hybrid` to combine your ground truth with Open-Meteo covariates.",
                    "",
                    f"## Scope Audit",
                    f"- Path: {cfg.artifacts_dir / 'data_scope_audit.csv'}",
                ]
            ),
            encoding="utf-8",
        )
        print("\nFINAL SUMMARY")
        print("- supervised_benchmark_completed: False")
        print(f"- reason: {failure_message}")
        print("- recommendation: switch to --mode user_csv or --mode hybrid")
        print(f"- total_runtime_seconds: {PROGRESS.elapsed_seconds()}")
        print(f"- avg_seconds_per_task: {PROGRESS.avg_seconds_per_task():.2f}")
        print(f"- final_eta_error_seconds: {PROGRESS.final_eta_error_seconds()}")
        print(f"- scope_audit_path: {cfg.artifacts_dir / 'data_scope_audit.csv'}")
        print(f"- report_path: {cfg.report_path}")
        return
    summary = fit_and_save_models(cfg, scope_level, raw, station_summary, download_logs)
    print("\nFINAL SUMMARY")
    print(f"- scope_level: {summary['scope_level']}")
    print(f"- station_count: {summary['station_count']}")
    print(f"- date_range: {summary['date_min']} .. {summary['date_max']}")
    print(f"- models_trained: {', '.join(summary.get('trained_models', []))}")
    print(f"- winner_model: {summary['winner_model']}")
    print(f"- total_runtime_seconds: {PROGRESS.elapsed_seconds()}")
    print(f"- avg_seconds_per_task: {PROGRESS.avg_seconds_per_task():.2f}")
    print(f"- final_eta_error_seconds: {PROGRESS.final_eta_error_seconds()}")
    print(f"- bundle_path: {summary['bundle_path']}")
    print(f"- report_path: {cfg.report_path}")
    print(f"- leaderboard_path: {cfg.leaderboard_path}")
    print(f"- fold_metrics_path: {cfg.fold_metrics_path}")
    print(f"- oof_path: {cfg.oof_path}")
    print(f"- scope_audit_path: {cfg.artifacts_dir / 'data_scope_audit.csv'}")


if __name__ == "__main__":
    main()
