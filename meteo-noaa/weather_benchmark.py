#!/usr/bin/env python3
"""
Hackathon-friendly one-file weather forecasting benchmark.

This script provides:
- source discovery and optional downloads
- data harmonization into a canonical schema
- leakage-safe feature engineering
- time-series validation with final holdout
- baseline + classical ML benchmark
- saved models, plots, predictions, and markdown report
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None  # type: ignore

try:
    import requests
except Exception:  # pragma: no cover
    requests = None  # type: ignore

try:
    import xarray as xr
except Exception:  # pragma: no cover
    xr = None  # type: ignore


TARGET_COLUMNS = [
    "temperature_2m",
    "precipitation_1h",
    "wind_speed_10m",
    "relative_humidity_2m",
    "surface_pressure",
]

MANDATORY_TARGETS = [
    "temperature_2m",
    "precipitation_1h",
    "wind_speed_10m",
]

FORECAST_FEATURE_COLUMNS = [
    "fc_temperature_2m",
    "fc_precipitation",
    "fc_wind_speed_10m",
    "fc_relative_humidity_2m",
    "fc_surface_pressure",
]

IDENTITY_COLUMNS = [
    "unique_id",
    "city_name",
    "station_id",
    "timestamp_utc",
    "latitude",
    "longitude",
    "elevation",
    "source",
]

QUALITY_COLUMNS = [
    "is_observed",
    "is_imputed",
    "missingness_flag",
]

FORECAST_META_COLUMNS = [
    "forecast_source",
    "forecast_issue_time_utc",
    "forecast_valid_time_utc",
    "lead_hours",
]

DEFAULT_HORIZONS = [6, 12, 24, 48]
DEFAULT_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
DEFAULT_WINDOWS = [3, 6, 12, 24, 48, 72, 168]
DEFAULT_MIN_ROWS = 200
DEFAULT_CV_SPLITS = 2
DEFAULT_HOLDOUT_FRACTION = 0.2


@dataclass
class BenchmarkConfig:
    data_root: Path = Path("data")
    outputs_root: Path = Path("outputs")
    horizons: List[int] = field(default_factory=lambda: DEFAULT_HORIZONS.copy())
    targets: List[str] = field(default_factory=lambda: MANDATORY_TARGETS.copy())
    optional_targets: List[str] = field(
        default_factory=lambda: ["relative_humidity_2m", "surface_pressure"]
    )
    lags: List[int] = field(default_factory=lambda: DEFAULT_LAGS.copy())
    rolling_windows: List[int] = field(default_factory=lambda: DEFAULT_WINDOWS.copy())
    cv_splits: int = DEFAULT_CV_SPLITS
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION
    min_rows_for_training: int = DEFAULT_MIN_ROWS
    random_state: int = 42
    noaa_station_ids: List[str] = field(default_factory=list)
    noaa_years: List[int] = field(default_factory=list)
    download_gfs: bool = False
    verbose: bool = True

    @property
    def raw_root(self) -> Path:
        return self.data_root / "raw"

    @property
    def processed_root(self) -> Path:
        return self.data_root / "processed"

    def ensure_dirs(self) -> None:
        for path in [
            self.raw_root / "kazhydromet",
            self.raw_root / "noaa_isd",
            self.raw_root / "era5_land",
            self.raw_root / "gfs",
            self.raw_root / "metadata",
            self.processed_root,
            self.outputs_root / "metrics",
            self.outputs_root / "models",
            self.outputs_root / "plots",
            self.outputs_root / "reports",
            self.outputs_root / "predictions",
            self.outputs_root / "logs",
        ]:
            path.mkdir(parents=True, exist_ok=True)


def setup_logging(log_path: Path, verbose: bool = True) -> logging.Logger:
    logger = logging.getLogger("weather_benchmark")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if verbose:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        logger.addHandler(console)
    logger.propagate = False
    return logger


LOGGER: logging.Logger = logging.getLogger("weather_benchmark")


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def safe_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def safe_read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_int_list(raw: Optional[str]) -> List[int]:
    if not raw:
        return []
    return [int(tok) for tok in re.split(r"[,\s;]+", raw.strip()) if tok]


def parse_str_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [tok for tok in re.split(r"[,\s;]+", raw.strip()) if tok]


def normalize_column_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def ensure_utc_datetime(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, errors="coerce", utc=True)
    return out.dt.tz_convert(None)


def to_numeric(series: pd.Series) -> pd.Series:
    if series is None:
        return series
    if series.dtype.kind in "biufc":
        return series
    cleaned = (
        series.astype(str)
        .str.replace(",", ".", regex=False)
        .str.replace("M", "", regex=False)
        .str.replace("T", "0.0", regex=False)
        .str.replace("trace", "0.0", case=False, regex=False)
        .str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def decode_noaa_tmp(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.split(",").str[0]
    # TMP is encoded as tenths of degrees Celsius, e.g. -0162,1 -> -16.2 C.
    out = pd.to_numeric(raw, errors="coerce") / 10.0
    out = out.where(np.isfinite(out) & (np.abs(out) < 900.0))
    return out


def decode_noaa_slp(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.split(",").str[0]
    out = pd.to_numeric(raw, errors="coerce") / 10.0
    out = out.where(np.isfinite(out) & (np.abs(out) < 9000.0))
    return out


def decode_noaa_wnd(series: pd.Series) -> pd.Series:
    # WND is encoded as "direction,quality,speed,quality,...".
    raw = series.astype(str)
    speed_token = raw.str.split(",").str[3]
    out = pd.to_numeric(speed_token, errors="coerce") / 10.0
    out = out.where(np.isfinite(out) & (np.abs(out) < 900.0))
    return out


def file_stem_no_ext(path: Path) -> str:
    return path.name[: -len(path.suffix)] if path.suffix else path.name


def write_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.suffix.lower() == ".parquet":
            df.to_parquet(path, index=False)
        elif path.suffix.lower() == ".csv":
            df.to_csv(path, index=False)
        else:
            df.to_csv(path.with_suffix(".csv"), index=False)
    except Exception as exc:
        LOGGER.warning("Could not write %s (%s); falling back to CSV.", path, exc)
        df.to_csv(path.with_suffix(".csv"), index=False)


def read_any_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in {".nc", ".netcdf"} and xr is not None:
        ds = xr.open_dataset(path)
        return ds.to_dataframe().reset_index()
    raise ValueError(f"Unsupported file format: {path}")


def download_file(url: str, destination: Path, logger: logging.Logger) -> bool:
    if requests is None:
        logger.warning("requests is not installed; cannot download %s", url)
        return False
    if destination.exists():
        logger.info("Skipping existing file: %s", destination)
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            with destination.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        logger.info("Downloaded %s -> %s", url, destination)
        return True
    except Exception as exc:
        logger.warning("Download failed for %s: %s", url, exc)
        return False


def setup_data_directories(config: BenchmarkConfig) -> Dict[str, Any]:
    config.ensure_dirs()
    manifest = {
        "created_at_utc": now_utc_iso(),
        "data_root": str(config.data_root.resolve()),
        "outputs_root": str(config.outputs_root.resolve()),
        "expected_raw_dirs": {
            "kazhydromet": str((config.raw_root / "kazhydromet").resolve()),
            "noaa_isd": str((config.raw_root / "noaa_isd").resolve()),
            "era5_land": str((config.raw_root / "era5_land").resolve()),
            "gfs": str((config.raw_root / "gfs").resolve()),
            "metadata": str((config.raw_root / "metadata").resolve()),
        },
    }
    safe_json_dump(manifest, config.raw_root / "metadata" / "setup_manifest.json")
    return manifest


def download_noaa_isd(
    station_ids: Sequence[str],
    years: Sequence[int],
    output_root: Path,
    logger: logging.Logger,
) -> Dict[str, Any]:
    if not station_ids or not years:
        return {"downloaded": [], "skipped": [], "failed": [], "note": "No station ids or years provided."}

    downloaded: List[str] = []
    skipped: List[str] = []
    failed: List[str] = []
    base = "https://www.ncei.noaa.gov/data/global-hourly/access"

    for year in years:
        for station in station_ids:
            station = station.strip().upper()
            destination = output_root / str(year) / f"{station}.csv"
            if destination.exists():
                skipped.append(str(destination))
                continue
            url = f"{base}/{year}/{station}.csv"
            if download_file(url, destination, logger):
                downloaded.append(str(destination))
            else:
                failed.append(url)

    return {
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "note": "NOAA ISD download uses NCEI global-hourly access CSV files.",
    }


def download_era5_land_if_configured(config: BenchmarkConfig, logger: logging.Logger) -> Dict[str, Any]:
    cds_rc = Path.home() / ".cdsapirc"
    if not cds_rc.exists():
        return {"available": False, "reason": "CDS API credentials not found. Using local files only."}
    try:
        import cdsapi  # type: ignore
    except Exception as exc:
        return {"available": False, "reason": f"cdsapi is not installed: {exc}"}
    client = cdsapi.Client()
    logger.info("CDS API is available. Provide a custom request externally if you want auto-download.")
    return {
        "available": True,
        "reason": "CDS API is configured; custom retrieval can be added per project needs.",
        "client": str(type(client).__name__),
    }


def is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _maybe_rename_by_alias(df: pd.DataFrame, aliases: Dict[str, Sequence[str]]) -> pd.DataFrame:
    columns = {normalize_column_name(c): c for c in df.columns}
    rename_map: Dict[str, str] = {}
    for canonical, alias_list in aliases.items():
        if canonical in df.columns:
            continue
        found = None
        for alias in alias_list:
            alias_norm = normalize_column_name(alias)
            if alias_norm in columns:
                found = columns[alias_norm]
                break
        if found is not None:
            rename_map[found] = canonical
    return df.rename(columns=rename_map)


def coerce_observation_units(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()
    if "temperature_2m" in out.columns:
        out["temperature_2m"] = to_numeric(out["temperature_2m"])
        if source.lower() in {"noaa_isd", "noaa", "isd"}:
            out["temperature_2m"] = (out["temperature_2m"] - 32.0) * 5.0 / 9.0
    if "precipitation_1h" in out.columns:
        out["precipitation_1h"] = to_numeric(out["precipitation_1h"])
        if source.lower() in {"noaa_isd", "noaa", "isd"}:
            out["precipitation_1h"] = out["precipitation_1h"] * 25.4
    if "wind_speed_10m" in out.columns:
        out["wind_speed_10m"] = to_numeric(out["wind_speed_10m"])
        if source.lower() in {"noaa_isd", "noaa", "isd"}:
            out["wind_speed_10m"] = out["wind_speed_10m"] * 0.44704
    if "relative_humidity_2m" in out.columns:
        out["relative_humidity_2m"] = to_numeric(out["relative_humidity_2m"])
    if "surface_pressure" in out.columns:
        out["surface_pressure"] = to_numeric(out["surface_pressure"])
        if source.lower() in {"noaa_isd", "noaa", "isd"}:
            out["surface_pressure"] = out["surface_pressure"] * 33.8638866667
    return out


def harmonize_generic_frame(df: pd.DataFrame, source: str, file_path: Optional[Path] = None) -> pd.DataFrame:
    out = df.copy()
    out.columns = [normalize_column_name(c) for c in out.columns]
    raw_tmp = out["tmp"].copy() if "tmp" in out.columns else None
    raw_slp = out["slp"].copy() if "slp" in out.columns else None
    raw_wnd = out["wnd"].copy() if "wnd" in out.columns else None
    alias_map = {
        "station_id": ["station", "stationid", "stid", "station_code", "wmo", "id"],
        "city_name": ["city", "station_name", "name", "location", "town"],
        "timestamp_utc": ["timestamp", "datetime", "date", "time", "observation_time", "valid_time", "utc_time"],
        "latitude": ["lat", "latitude_deg", "y", "station_latitude"],
        "longitude": ["lon", "lng", "long", "longitude_deg", "x", "station_longitude"],
        "elevation": ["elev", "altitude", "height", "station_elevation"],
        "temperature_2m": ["temp", "tmp", "t2m", "air_temperature", "temperature", "dry_bulb_temperature"],
        "precipitation_1h": ["precip", "rain", "rainfall", "precipitation", "hourly_precipitation"],
        "wind_speed_10m": ["wind", "wnd", "windspeed", "wind_speed", "hourly_wind_speed"],
        "relative_humidity_2m": ["humidity", "rh", "relative_humidity", "hourly_relative_humidity"],
        "surface_pressure": ["pressure", "slp", "station_pressure", "sea_level_pressure", "surface_air_pressure"],
        "forecast_issue_time_utc": ["issue_time", "forecast_issue_time", "model_run_time"],
        "forecast_valid_time_utc": ["valid_time", "forecast_valid_time", "target_time"],
        "lead_hours": ["lead", "lead_time", "forecast_hour", "fhour"],
        "fc_temperature_2m": ["fc_temp", "forecast_temperature_2m", "temperature_forecast"],
        "fc_precipitation": ["fc_precip", "forecast_precipitation", "precipitation_forecast"],
        "fc_wind_speed_10m": ["fc_wind", "forecast_wind_speed_10m", "wind_forecast"],
        "fc_relative_humidity_2m": ["fc_humidity", "forecast_relative_humidity_2m", "humidity_forecast"],
        "fc_surface_pressure": ["fc_pressure", "forecast_surface_pressure", "pressure_forecast"],
    }
    out = _maybe_rename_by_alias(out, alias_map)

    if "timestamp_utc" in out.columns:
        out["timestamp_utc"] = ensure_utc_datetime(out["timestamp_utc"])
    elif "forecast_valid_time_utc" in out.columns:
        out["timestamp_utc"] = ensure_utc_datetime(out["forecast_valid_time_utc"])
    else:
        out["timestamp_utc"] = pd.NaT

    if "forecast_issue_time_utc" in out.columns:
        out["forecast_issue_time_utc"] = ensure_utc_datetime(out["forecast_issue_time_utc"])
    if "forecast_valid_time_utc" in out.columns:
        out["forecast_valid_time_utc"] = ensure_utc_datetime(out["forecast_valid_time_utc"])
    if "lead_hours" in out.columns:
        out["lead_hours"] = pd.to_numeric(out["lead_hours"], errors="coerce")

    for col in ["latitude", "longitude", "elevation"]:
        if col in out.columns:
            out[col] = to_numeric(out[col])
    for col in TARGET_COLUMNS + FORECAST_FEATURE_COLUMNS:
        if col in out.columns:
            out[col] = to_numeric(out[col])
    if source.lower() == "noaa_global_hourly":
        if raw_tmp is not None:
            out["temperature_2m"] = decode_noaa_tmp(raw_tmp)
        if raw_slp is not None:
            out["surface_pressure"] = decode_noaa_slp(raw_slp)
        if raw_wnd is not None:
            out["wind_speed_10m"] = decode_noaa_wnd(raw_wnd)
    out = coerce_observation_units(out, source)

    if "station_id" not in out.columns:
        out["station_id"] = file_stem_no_ext(file_path) if file_path is not None else "unknown_station"
    out["station_id"] = out["station_id"].astype(str)
    if "city_name" not in out.columns:
        out["city_name"] = out["station_id"]
    out["city_name"] = out["city_name"].astype(str)
    if "unique_id" not in out.columns:
        out["unique_id"] = out["station_id"].astype(str)
    if "source" not in out.columns:
        out["source"] = source
    out["source"] = out["source"].astype(str)
    if "is_observed" not in out.columns:
        out["is_observed"] = 1 if source.lower() not in {"gfs", "era5_land"} else 0
    if "is_imputed" not in out.columns:
        out["is_imputed"] = 0
    if "missingness_flag" not in out.columns:
        out["missingness_flag"] = (
            out[[c for c in TARGET_COLUMNS if c in out.columns]].isna().any(axis=1).astype(int)
            if any(c in out.columns for c in TARGET_COLUMNS)
            else 0
        )
    for col in TARGET_COLUMNS + FORECAST_META_COLUMNS + FORECAST_FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    ordered_cols = IDENTITY_COLUMNS + TARGET_COLUMNS + FORECAST_META_COLUMNS + FORECAST_FEATURE_COLUMNS + QUALITY_COLUMNS
    for col in out.columns:
        if col not in ordered_cols:
            ordered_cols.append(col)
    return out.loc[:, [c for c in ordered_cols if c in out.columns]]


def harmonize_kazhydromet_file(path: Path) -> pd.DataFrame:
    return harmonize_generic_frame(read_any_table(path), source="kazhydromet", file_path=path)


def harmonize_noaa_isd_file(path: Path) -> pd.DataFrame:
    df = read_any_table(path)
    df.columns = [normalize_column_name(c) for c in df.columns]
    aliases = {
        "timestamp_utc": ["date", "timestamp", "datetime", "obs_time_utc"],
        "station_id": ["station", "station_id", "id"],
        "city_name": ["name", "station_name"],
        "latitude": ["latitude"],
        "longitude": ["longitude"],
        "elevation": ["elevation"],
        "temperature_2m": ["hourly_dry_bulb_temperature", "temperature", "dry_bulb_temperature"],
        "precipitation_1h": ["hourly_precipitation", "precipitation", "rainfall"],
        "wind_speed_10m": ["hourly_wind_speed", "wind_speed", "windspeed"],
        "relative_humidity_2m": ["hourly_relative_humidity", "relative_humidity"],
        "surface_pressure": ["hourly_station_pressure", "station_pressure", "pressure"],
    }
    return harmonize_generic_frame(_maybe_rename_by_alias(df, aliases), source="noaa_isd", file_path=path)


def harmonize_era5_land_file(path: Path) -> pd.DataFrame:
    return harmonize_generic_frame(read_any_table(path), source="era5_land", file_path=path)


def harmonize_gfs_file(path: Path) -> pd.DataFrame:
    return harmonize_generic_frame(read_any_table(path), source="gfs", file_path=path)


def harmonize_noaa_global_hourly_file(path: Path) -> pd.DataFrame:
    return harmonize_generic_frame(read_any_table(path), source="noaa_global_hourly", file_path=path)


def load_local_forecast_like_files(raw_dir: Path, source_name: str) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    if not raw_dir.exists():
        return frames
    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".parquet", ".json", ".xlsx", ".xls", ".nc", ".netcdf"}:
            continue
        try:
            df = read_any_table(path)
            df["source"] = source_name
            df["source_file"] = str(path)
            frames.append(df)
        except Exception as exc:
            LOGGER.warning("Could not read %s: %s", path, exc)
    return frames


def load_source_frames(config: BenchmarkConfig, logger: logging.Logger) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    source_report: Dict[str, Any] = {}
    frames: List[pd.DataFrame] = []
    source_loaders = [
        ("kazhydromet", config.raw_root / "kazhydromet", harmonize_kazhydromet_file),
        ("noaa_isd", config.raw_root / "noaa_isd", harmonize_noaa_isd_file),
        ("era5_land", config.raw_root / "era5_land", harmonize_era5_land_file),
        ("gfs", config.raw_root / "gfs", harmonize_gfs_file),
    ]
    raw_noaa_dir = config.raw_root / "noaa_global_hourly" / "station_year"
    processed_noaa_dir = config.processed_root / "noaa_global_hourly"
    if raw_noaa_dir.exists() and any(raw_noaa_dir.rglob("*.csv")):
        source_loaders.append(("noaa_global_hourly", raw_noaa_dir, harmonize_noaa_global_hourly_file))
    elif processed_noaa_dir.exists():
        source_loaders.append(("noaa_global_hourly_processed", processed_noaa_dir, harmonize_noaa_global_hourly_file))
    for source_name, source_dir, harmonizer in source_loaders:
        files = [
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".csv", ".parquet", ".json", ".xlsx", ".xls", ".nc", ".netcdf"}
        ]
        source_report[source_name] = {"files_found": len(files), "files": [str(p) for p in files[:20]]}
        for path in files:
            try:
                frames.append(harmonizer(path))
            except Exception as exc:
                logger.warning("Failed to harmonize %s: %s", path, exc)
    if not frames:
        empty = pd.DataFrame(
            columns=IDENTITY_COLUMNS + TARGET_COLUMNS + FORECAST_META_COLUMNS + FORECAST_FEATURE_COLUMNS + QUALITY_COLUMNS
        )
        return empty, source_report
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["timestamp_utc"] = ensure_utc_datetime(combined["timestamp_utc"])
    for col in ["forecast_issue_time_utc", "forecast_valid_time_utc"]:
        if col in combined.columns:
            combined[col] = ensure_utc_datetime(combined[col])
    combined = combined.sort_values(["station_id", "timestamp_utc", "source"], kind="mergesort").reset_index(drop=True)
    return combined, source_report


def aggregate_to_hourly(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    work = df.copy()
    work["timestamp_utc"] = ensure_utc_datetime(work["timestamp_utc"])
    work = work.dropna(subset=["timestamp_utc"])
    work["timestamp_utc"] = work["timestamp_utc"].dt.floor("h")
    forecast_rows = work[work["forecast_valid_time_utc"].notna()].copy()
    obs_rows = work[work["forecast_valid_time_utc"].isna()].copy()
    agg_dict: Dict[str, Any] = {
        "unique_id": "first",
        "city_name": "first",
        "station_id": "first",
        "latitude": "first",
        "longitude": "first",
        "elevation": "first",
        "source": lambda s: ",".join(sorted(set(map(str, s.dropna())))) if len(s.dropna()) else "",
        "is_observed": "max",
        "is_imputed": "max",
        "missingness_flag": "max",
    }
    for col in TARGET_COLUMNS:
        agg_dict[col] = "mean"
    obs_grouped = (
        obs_rows.groupby(["station_id", "timestamp_utc"], as_index=False, dropna=False).agg(agg_dict).reset_index(drop=True)
    )
    if not forecast_rows.empty:
        forecast_rows = forecast_rows.copy()
        for col in TARGET_COLUMNS:
            if col not in forecast_rows.columns:
                forecast_rows[col] = np.nan
        obs_grouped = pd.concat([obs_grouped, forecast_rows], ignore_index=True, sort=False)
    obs_grouped["unique_id"] = obs_grouped["unique_id"].fillna(obs_grouped["station_id"].astype(str))
    obs_grouped["city_name"] = obs_grouped["city_name"].fillna(obs_grouped["station_id"].astype(str))
    obs_grouped["timestamp_utc"] = ensure_utc_datetime(obs_grouped["timestamp_utc"])
    obs_grouped = obs_grouped.sort_values(["station_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    logger.info("Aggregated to hourly-like canonical table with %d rows.", len(obs_grouped))
    return obs_grouped


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["timestamp_utc"], errors="coerce")
    hour = ts.dt.hour.astype("float64")
    day_of_week = ts.dt.dayofweek.astype("float64")
    month = ts.dt.month.astype("float64")
    day_of_year = ts.dt.dayofyear.astype("float64")
    out["hour"] = hour
    out["day_of_week"] = day_of_week
    out["month"] = month
    out["day_of_year"] = day_of_year
    out["weekend"] = (day_of_week >= 5).astype("float64")
    out["sin_hour"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["sin_day_of_year"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    out["cos_day_of_year"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    return out


def add_group_lag_features(
    df: pd.DataFrame,
    group_col: str,
    target_cols: Sequence[str],
    lags: Sequence[int],
    windows: Sequence[int],
) -> pd.DataFrame:
    out = df.copy().sort_values([group_col, "timestamp_utc"], kind="mergesort")
    grouped = out.groupby(group_col, dropna=False)
    feature_frames: List[pd.DataFrame] = []
    for target in target_cols:
        if target not in out.columns:
            continue
        target_features: Dict[str, pd.Series] = {}
        for lag in lags:
            target_features[f"{target}_lag_{lag}h"] = grouped[target].shift(lag)
        shifted = grouped[target].shift(1)
        for window in windows:
            roll = shifted.groupby(out[group_col]).rolling(window=window, min_periods=1)
            target_features[f"{target}_roll_mean_{window}h"] = roll.mean().reset_index(level=0, drop=True)
            target_features[f"{target}_roll_std_{window}h"] = roll.std().reset_index(level=0, drop=True)
            if window in {6, 12, 24, 48}:
                target_features[f"{target}_roll_min_{window}h"] = roll.min().reset_index(level=0, drop=True)
                target_features[f"{target}_roll_max_{window}h"] = roll.max().reset_index(level=0, drop=True)
            if target == "precipitation_1h":
                target_features[f"{target}_roll_sum_{window}h"] = roll.sum().reset_index(level=0, drop=True)
        feature_frames.append(pd.DataFrame(target_features, index=out.index))
    if feature_frames:
        out = pd.concat([out] + feature_frames, axis=1)
    out = out.copy()
    out["station_code"] = out[group_col].astype("category").cat.codes.astype("float64")
    out["city_code"] = (
        out["city_name"].astype("category").cat.codes.astype("float64")
        if "city_name" in out.columns
        else out[group_col].astype("category").cat.codes.astype("float64")
    )
    return out


def add_forecast_covariates_for_samples(
    samples: pd.DataFrame,
    source_df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    if samples.empty:
        return samples
    if source_df.empty or "forecast_valid_time_utc" not in source_df.columns:
        for col in FORECAST_FEATURE_COLUMNS:
            if col not in samples.columns:
                samples[col] = np.nan
        return samples
    covariate_rows = source_df[source_df["forecast_valid_time_utc"].notna()].copy()
    if covariate_rows.empty:
        for col in FORECAST_FEATURE_COLUMNS:
            if col not in samples.columns:
                samples[col] = np.nan
        return samples
    covariate_rows["forecast_issue_time_utc"] = ensure_utc_datetime(covariate_rows["forecast_issue_time_utc"])
    covariate_rows["forecast_valid_time_utc"] = ensure_utc_datetime(covariate_rows["forecast_valid_time_utc"])
    samples = samples.copy()
    samples["_sample_id"] = np.arange(len(samples))
    merged = samples.merge(
        covariate_rows[
            ["station_id", "forecast_issue_time_utc", "forecast_valid_time_utc"]
            + [c for c in FORECAST_FEATURE_COLUMNS if c in covariate_rows.columns]
        ],
        left_on=["station_id", "label_time"],
        right_on=["station_id", "forecast_valid_time_utc"],
        how="left",
        suffixes=("", "_fc"),
    )
    merged = merged[merged["forecast_issue_time_utc"].isna() | (merged["forecast_issue_time_utc"] <= merged["origin_time"])]
    if merged.empty:
        logger.info("No leakage-safe forecast covariates were available for the requested samples.")
        samples = samples.drop(columns=["_sample_id"], errors="ignore")
        for col in FORECAST_FEATURE_COLUMNS:
            if col not in samples.columns:
                samples[col] = np.nan
        return samples
    merged = merged.sort_values(["_sample_id", "forecast_issue_time_utc"], kind="mergesort")
    merged = merged.groupby("_sample_id", as_index=False).tail(1)
    base = samples.copy()
    result = base.merge(
        merged[["_sample_id"] + [c for c in FORECAST_FEATURE_COLUMNS if c in merged.columns]],
        on="_sample_id",
        how="left",
    )
    result = result.drop(columns=["_sample_id"], errors="ignore")
    for col in FORECAST_FEATURE_COLUMNS:
        if col not in result.columns:
            result[col] = np.nan
    return result


def build_supervised_frame(
    df: pd.DataFrame,
    target: str,
    horizon_hours: int,
    config: BenchmarkConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    history = df[df["forecast_valid_time_utc"].isna()].copy() if "forecast_valid_time_utc" in df.columns else df.copy()
    work = history.copy()
    work = work[work["timestamp_utc"].notna()].copy()
    work = work.sort_values(["station_id", "timestamp_utc"], kind="mergesort")
    horizon_shift = int(horizon_hours)
    work["_label"] = work.groupby("station_id")[target].shift(-horizon_shift)
    work["label_time"] = work["timestamp_utc"] + pd.to_timedelta(horizon_shift, unit="h")
    work["origin_time"] = work["timestamp_utc"]
    work = work[work["_label"].notna()].copy()
    work = add_calendar_features(work)
    work = add_group_lag_features(work, "station_id", TARGET_COLUMNS, config.lags, config.rolling_windows)
    work = work.dropna(subset=["station_id", "origin_time", "label_time"])
    work["y"] = work["_label"]
    work = work.drop(columns=["_label"], errors="ignore")
    feature_cols = [
        c
        for c in work.columns
        if any(
            token in c
            for token in [
                "_lag_",
                "_roll_",
                "sin_",
                "cos_",
                "hour",
                "day_of_week",
                "month",
                "day_of_year",
                "weekend",
                "station_code",
                "city_code",
                "latitude",
                "longitude",
                "elevation",
                "is_observed",
                "is_imputed",
                "missingness_flag",
                "feature_missingness",
                "fc_",
            ]
        )
    ]
    work["feature_missingness"] = work[feature_cols].isna().mean(axis=1) if feature_cols else 0.0
    work["missingness_flag"] = (work["feature_missingness"] > 0.4).astype(int)
    work = add_forecast_covariates_for_samples(work, df, logger)
    forbidden = {
        "_label",
        "timestamp_utc",
        "forecast_valid_time_utc",
        "forecast_issue_time_utc",
    }
    work = work.drop(columns=[c for c in work.columns if c in forbidden], errors="ignore")
    work["target_name"] = target
    work["horizon_hours"] = int(horizon_hours)
    work["horizon_label"] = f"{horizon_hours}h"
    return work


def candidate_feature_columns(df: pd.DataFrame, target: str) -> List[str]:
    exclude = {
        "y",
        "target_name",
        "horizon_hours",
        "horizon_label",
        "station_id",
        "city_name",
        "unique_id",
        "source",
        "label_time",
        "origin_time",
        "timestamp_utc",
        "forecast_source",
        "forecast_issue_time_utc",
        "forecast_valid_time_utc",
    }
    cols = []
    for col in df.columns:
        if col in exclude or col == target:
            continue
        if col.startswith("fc_") or "_lag_" in col or "_roll_" in col or col in {
            "latitude",
            "longitude",
            "elevation",
            "station_code",
            "city_code",
            "hour",
            "day_of_week",
            "month",
            "day_of_year",
            "weekend",
            "sin_hour",
            "cos_hour",
            "sin_day_of_year",
            "cos_day_of_year",
            "is_observed",
            "is_imputed",
            "missingness_flag",
            "feature_missingness",
        }:
            cols.append(col)
    return sorted(dict.fromkeys([c for c in cols if pd.api.types.is_numeric_dtype(df[c])]))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 0
    if not np.any(mask):
        return np.nan
    return float(np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100.0)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype="float64")
    y_pred_arr = np.asarray(y_pred, dtype="float64")
    finite = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    if not finite.any():
        return {"mae": np.nan, "rmse": np.nan, "smape": np.nan, "r2": np.nan}
    y_true_arr = y_true_arr[finite]
    y_pred_arr = y_pred_arr[finite]
    try:
        r2_val = float(r2_score(y_true_arr, y_pred_arr))
    except Exception:
        r2_val = np.nan
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(rmse(y_true_arr, y_pred_arr)),
        "smape": float(smape(y_true_arr, y_pred_arr)),
        "r2": r2_val,
    }


def time_series_splits(
    df: pd.DataFrame,
    n_splits: int,
    holdout_fraction: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]]:
    work = df.sort_values("label_time").reset_index(drop=True)
    unique_times = pd.Index(pd.to_datetime(work["label_time"]).dropna().sort_values().unique())
    if len(unique_times) < max(10, n_splits + 2):
        return work, work.iloc[0:0].copy(), []
    holdout_size = max(1, int(len(unique_times) * holdout_fraction))
    holdout_start = unique_times[-holdout_size]
    train_df = work[work["label_time"] < holdout_start].copy()
    holdout_df = work[work["label_time"] >= holdout_start].copy()
    train_times = pd.Index(pd.to_datetime(train_df["label_time"]).dropna().sort_values().unique())
    if len(train_times) < max(10, n_splits + 2):
        return train_df, holdout_df, []
    fold_sizes = np.linspace(0.55, 0.9, n_splits)
    splits: List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = []
    for i, frac in enumerate(fold_sizes, start=1):
        split_idx = int(len(train_times) * frac)
        split_idx = min(max(split_idx, 1), len(train_times) - 1)
        test_start = train_times[split_idx]
        if i < n_splits:
            next_idx = int(len(train_times) * min(frac + 0.08, 0.98))
            next_idx = min(max(next_idx, split_idx + 1), len(train_times) - 1)
            test_end = train_times[next_idx]
        else:
            test_end = holdout_start
        train_mask = train_df["label_time"] < test_start
        test_mask = (train_df["label_time"] >= test_start) & (train_df["label_time"] < test_end)
        train_idx = train_df.index[train_mask].to_numpy()
        test_idx = train_df.index[test_mask].to_numpy()
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        splits.append((train_idx, test_idx, {"fold": i, "test_start": str(test_start), "test_end": str(test_end)}))
    return train_df, holdout_df, splits


def rank_models(leaderboard: pd.DataFrame) -> pd.DataFrame:
    if leaderboard.empty:
        return leaderboard
    rank_df = leaderboard.copy()
    for metric in ["cv_rmse", "cv_mae", "cv_smape"]:
        if metric in rank_df.columns:
            rank_df[f"{metric}_rank"] = rank_df.groupby(["target", "horizon_hours"])[metric].rank(method="average")
    rank_cols = [c for c in rank_df.columns if c.endswith("_rank")]
    rank_df["aggregated_rank"] = rank_df[rank_cols].mean(axis=1) if rank_cols else np.nan
    return rank_df.sort_values(["target", "horizon_hours", "aggregated_rank", "cv_rmse"], ascending=[True, True, True, True])


def available_optional_models() -> Dict[str, bool]:
    availability = {"lightgbm": False, "xgboost": False, "catboost": False, "chronos": False}
    try:
        import lightgbm  # type: ignore

        availability["lightgbm"] = True
    except Exception:
        pass
    try:
        import xgboost  # type: ignore

        availability["xgboost"] = True
    except Exception:
        pass
    try:
        import catboost  # type: ignore

        availability["catboost"] = True
    except Exception:
        pass
    try:
        from chronos import ChronosPipeline  # type: ignore

        availability["chronos"] = True
    except Exception:
        pass
    return availability


def build_model(model_name: str, random_state: int = 42) -> Tuple[Any, str]:
    model_name = model_name.lower()
    if model_name == "naive":
        return None, "naive"
    if model_name == "seasonal_naive":
        return None, "seasonal_naive"
    if model_name == "ridge":
        return (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=2.0, random_state=random_state)),
                ]
            ),
            "ridge",
        )
    optional = available_optional_models()
    if model_name == "lightgbm" and optional["lightgbm"]:
        from lightgbm import LGBMRegressor  # type: ignore

        return (
            LGBMRegressor(
                n_estimators=30,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=random_state,
                n_jobs=-1,
            ),
            "lightgbm",
        )
    if model_name == "xgboost" and optional["xgboost"]:
        from xgboost import XGBRegressor  # type: ignore

        return (
            XGBRegressor(
                n_estimators=40,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="reg:squarederror",
                random_state=random_state,
                tree_method="hist",
                n_jobs=-1,
            ),
            "xgboost",
        )
    if model_name == "catboost" and optional["catboost"]:
        from catboost import CatBoostRegressor  # type: ignore

        return (
            CatBoostRegressor(
                iterations=40,
                depth=6,
                learning_rate=0.05,
                loss_function="RMSE",
                verbose=False,
                random_seed=random_state,
                thread_count=-1,
            ),
            "catboost",
        )
    raise ValueError(f"Model not available or not installed: {model_name}")


def naive_predict(train_y: np.ndarray, n: int) -> np.ndarray:
    if len(train_y) == 0:
        return np.full(n, np.nan)
    return np.full(n, train_y[-1])


def seasonal_naive_predict(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    target: str,
    season_lag_hours: int = 24,
) -> np.ndarray:
    preds: List[float] = []
    history = train_frame.sort_values(["station_id", "origin_time"]).copy()
    station_history: Dict[Any, Tuple[np.ndarray, np.ndarray]] = {}
    for station_id, group in history.groupby("station_id", dropna=False):
        times = pd.to_datetime(group["origin_time"], errors="coerce").to_numpy(dtype="datetime64[ns]")
        values = group["y"].to_numpy(dtype="float64")
        station_history[station_id] = (times, values)
    for _, row in test_frame.iterrows():
        station = row["station_id"]
        origin_time = row["origin_time"]
        candidate_time = origin_time - pd.to_timedelta(season_lag_hours, unit="h")
        hist = station_history.get(station)
        if hist is None or pd.isna(candidate_time):
            preds.append(np.nan)
        else:
            times, values = hist
            idx = np.searchsorted(times, np.datetime64(candidate_time), side="right") - 1
            if idx < 0 or idx >= len(values):
                preds.append(np.nan)
            else:
                preds.append(float(values[idx]))
    return np.asarray(preds, dtype="float64")


def fit_predict_model(
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target: str,
    random_state: int,
) -> Tuple[np.ndarray, Optional[Any], str]:
    model_key = model_name.lower()
    if train_df.empty or test_df.empty:
        return np.full(len(test_df), np.nan), None, "empty_split"
    if model_key == "naive":
        preds = naive_predict(train_df["y"].to_numpy(dtype="float64"), len(test_df))
        return preds, None, "ok"
    if model_key == "seasonal_naive":
        preds = seasonal_naive_predict(train_df, test_df, target=target)
        return preds, None, "ok"
    try:
        model, _ = build_model(model_key, random_state=random_state)
    except Exception as exc:
        return np.full(len(test_df), np.nan), None, f"skipped:{exc}"
    X_train = train_df[list(feature_cols)].apply(pd.to_numeric, errors="coerce")
    y_train = train_df["y"].astype("float64")
    X_test = test_df[list(feature_cols)].apply(pd.to_numeric, errors="coerce")
    try:
        model.fit(X_train, y_train)
        preds = np.asarray(model.predict(X_test), dtype="float64")
        return preds, model, "ok"
    except Exception as exc:
        return np.full(len(test_df), np.nan), None, f"fit_failed:{exc}"


def extract_feature_importance(model: Any, feature_cols: Sequence[str]) -> Optional[pd.DataFrame]:
    if model is None:
        return None
    base_model = model
    if isinstance(model, Pipeline):
        base_model = model.named_steps.get("model", model)
    importance = None
    if hasattr(base_model, "feature_importances_"):
        importance = np.asarray(base_model.feature_importances_, dtype="float64")
    elif hasattr(base_model, "coef_"):
        coef = np.asarray(base_model.coef_, dtype="float64")
        if coef.ndim > 1:
            coef = np.mean(np.abs(coef), axis=0)
        importance = np.abs(coef)
    if importance is None or len(importance) != len(feature_cols):
        return None
    df = pd.DataFrame({"feature": list(feature_cols), "importance": importance})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)
def benchmark_one_target_horizon(
    df: pd.DataFrame,
    target: str,
    horizon_hours: int,
    config: BenchmarkConfig,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    sup = build_supervised_frame(df, target=target, horizon_hours=horizon_hours, config=config, logger=logger)
    if sup.empty or "y" not in sup.columns:
        return pd.DataFrame(), pd.DataFrame(), {"status": "skipped", "reason": "No supervised rows"}, pd.DataFrame(), pd.DataFrame()
    feature_cols = candidate_feature_columns(sup, target=target)
    if not feature_cols:
        return pd.DataFrame(), pd.DataFrame(), {"status": "skipped", "reason": "No feature columns"}, pd.DataFrame(), pd.DataFrame()
    sup = sup.dropna(subset=["y"]).copy()
    sup = sup[np.isfinite(sup["y"].astype("float64"))]
    train_df, holdout_df, splits = time_series_splits(sup, config.cv_splits, config.holdout_fraction)
    if train_df.empty or len(train_df) < config.min_rows_for_training:
        return pd.DataFrame(), pd.DataFrame(), {"status": "skipped", "reason": "Insufficient rows for training"}, pd.DataFrame(), pd.DataFrame()

    optional = available_optional_models()
    model_candidates = [
        "naive",
        "seasonal_naive",
        "ridge",
        "lightgbm" if optional["lightgbm"] else None,
        "xgboost" if optional["xgboost"] else None,
        "catboost" if optional["catboost"] else None,
    ]
    model_candidates = [m for m in model_candidates if m is not None]
    fold_rows: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []
    model_summaries: List[Dict[str, Any]] = []
    fit_artifacts: Dict[str, Any] = {}

    if not splits:
        logger.warning("No CV splits were created for target=%s horizon=%sh; using holdout only.", target, horizon_hours)

    for model_name in model_candidates:
        fold_metrics: List[Dict[str, float]] = []
        for train_idx, test_idx, split_meta in splits:
            split_train = train_df.loc[train_idx].copy()
            split_test = train_df.loc[test_idx].copy()
            preds, fitted, status = fit_predict_model(
                model_name=model_name,
                train_df=split_train,
                test_df=split_test,
                feature_cols=feature_cols,
                target=target,
                random_state=config.random_state,
            )
            metrics = compute_metrics(split_test["y"].to_numpy(), preds)
            fold_rows.append(
                {
                    "target": target,
                    "horizon_hours": horizon_hours,
                    "horizon_label": f"{horizon_hours}h",
                    "model_name": model_name,
                    "split_type": "cv",
                    "status": status,
                    **split_meta,
                    **metrics,
                    "n_train": int(len(split_train)),
                    "n_test": int(len(split_test)),
                }
            )
            fold_metrics.append(metrics)

        if not holdout_df.empty:
            preds_h, fitted_h, status_h = fit_predict_model(
                model_name=model_name,
                train_df=train_df,
                test_df=holdout_df,
                feature_cols=feature_cols,
                target=target,
                random_state=config.random_state,
            )
            holdout_metrics = compute_metrics(holdout_df["y"].to_numpy(), preds_h)
            holdout_rows.append(
                {
                    "target": target,
                    "horizon_hours": horizon_hours,
                    "horizon_label": f"{horizon_hours}h",
                    "model_name": model_name,
                    "split_type": "holdout",
                    "status": status_h,
                    **holdout_metrics,
                    "n_train": int(len(train_df)),
                    "n_test": int(len(holdout_df)),
                }
            )
            if model_name not in {"naive", "seasonal_naive"} and fitted_h is not None:
                fit_artifacts[model_name] = fitted_h
        else:
            holdout_metrics = {"mae": np.nan, "rmse": np.nan, "smape": np.nan, "r2": np.nan}

        model_summaries.append(
            {
                "target": target,
                "horizon_hours": horizon_hours,
                "horizon_label": f"{horizon_hours}h",
                "model_name": model_name,
                "cv_mae": float(np.nanmean([m["mae"] for m in fold_metrics])) if fold_metrics else np.nan,
                "cv_rmse": float(np.nanmean([m["rmse"] for m in fold_metrics])) if fold_metrics else np.nan,
                "cv_smape": float(np.nanmean([m["smape"] for m in fold_metrics])) if fold_metrics else np.nan,
                "cv_r2": float(np.nanmean([m["r2"] for m in fold_metrics])) if fold_metrics else np.nan,
                "holdout_mae": holdout_metrics["mae"],
                "holdout_rmse": holdout_metrics["rmse"],
                "holdout_smape": holdout_metrics["smape"],
                "holdout_r2": holdout_metrics["r2"],
                "feature_count": len(feature_cols),
                "status": "ok",
            }
        )

    summary_df = pd.DataFrame(model_summaries)
    summary_df = rank_models(summary_df)
    best_row = summary_df.sort_values(["aggregated_rank", "cv_rmse"], ascending=[True, True]).head(1)
    best_model_name = best_row.iloc[0]["model_name"] if not best_row.empty else "ridge"
    final_status = "ok"
    final_model = None
    if best_model_name in {"naive", "seasonal_naive"}:
        final_model = {"model_name": best_model_name, "strategy": best_model_name, "feature_cols": feature_cols}
    else:
        try:
            final_model, _ = build_model(best_model_name, random_state=config.random_state)
            X_train = train_df[list(feature_cols)].apply(pd.to_numeric, errors="coerce")
            y_train = train_df["y"].astype("float64")
            final_model.fit(X_train, y_train)
        except Exception as exc:
            logger.warning("Could not refit final %s model for %s/%sh: %s", best_model_name, target, horizon_hours, exc)
            final_status = f"refit_failed:{exc}"
            final_model = None
    artifacts = {
        "target": target,
        "horizon_hours": horizon_hours,
        "horizon_label": f"{horizon_hours}h",
        "best_model_name": best_model_name,
        "feature_cols": feature_cols,
        "final_model": final_model,
        "final_status": final_status,
        "best_model_summary": best_row.to_dict(orient="records")[0] if not best_row.empty else {},
    }
    return pd.DataFrame(fold_rows), pd.DataFrame(holdout_rows), artifacts, summary_df, sup


def save_model_artifact(artifact: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {k: v for k, v in artifact.items() if k != "final_model"},
        "saved_at_utc": now_utc_iso(),
    }
    if joblib is not None and artifact.get("final_model") is not None:
        model_path = path.with_suffix(".joblib")
        joblib.dump(artifact["final_model"], model_path)
        payload["model_file"] = str(model_path.name)
    else:
        payload["model_file"] = None
    safe_json_dump(payload, path)


def plot_actual_vs_predicted(y_true: Sequence[float], y_pred: Sequence[float], path: Path, title: str) -> None:
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true[mask], y_pred[mask], s=18, alpha=0.7)
    minv = float(np.nanmin([y_true[mask].min(), y_pred[mask].min()]))
    maxv = float(np.nanmax([y_true[mask].max(), y_pred[mask].max()]))
    ax.plot([minv, maxv], [minv, maxv], linestyle="--", color="black", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_residuals(residuals: Sequence[float], path: Path, title: str) -> None:
    residuals = np.asarray(residuals, dtype="float64")
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(residuals, bins=30, alpha=0.8, color="#4c72b0", edgecolor="white")
    ax.axvline(0, linestyle="--", color="black", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Residual")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_feature_importance(df: pd.DataFrame, path: Path, title: str) -> None:
    if df.empty:
        return
    top = df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(top))))
    ax.barh(top["feature"], top["importance"], color="#55a868")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.grid(True, axis="x", alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_leaderboard(df: pd.DataFrame, path: Path, title: str) -> None:
    if df.empty:
        return
    work = df.copy()
    if "aggregated_rank" not in work.columns:
        work = rank_models(work)
    best = work.sort_values("aggregated_rank").head(20)
    labels = best["target"].astype(str) + " / +" + best["horizon_hours"].astype(str) + "h / " + best["model_name"].astype(str)
    fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(best))))
    ax.barh(labels.iloc[::-1], best["aggregated_rank"].iloc[::-1], color="#c44e52")
    ax.set_title(title)
    ax.set_xlabel("Aggregated rank")
    ax.grid(True, axis="x", alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_horizon_error(df: pd.DataFrame, path: Path, title: str) -> None:
    if df.empty or "cv_rmse" not in df.columns:
        return
    agg = df.groupby(["horizon_hours", "model_name"], as_index=False)["cv_rmse"].mean()
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name, group in agg.groupby("model_name"):
        group = group.sort_values("horizon_hours")
        ax.plot(group["horizon_hours"], group["cv_rmse"], marker="o", label=model_name)
    ax.set_title(title)
    ax.set_xlabel("Horizon (hours)")
    ax.set_ylabel("CV RMSE")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def dataframe_to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return ""
    limited = df.head(max_rows).copy()
    try:
        return limited.to_markdown(index=False)
    except Exception:
        header = " | ".join(map(str, limited.columns))
        sep = " | ".join(["---"] * len(limited.columns))
        rows = [" | ".join("" if pd.isna(v) else str(v) for v in row) for row in limited.itertuples(index=False, name=None)]
        return "\n".join([f"| {header} |", f"| {sep} |", *[f"| {row} |" for row in rows]])


def summarize_missingness(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    summary: Dict[str, Any] = {}
    cols = [c for c in TARGET_COLUMNS + FORECAST_FEATURE_COLUMNS if c in df.columns]
    for col in cols:
        summary[col] = {
            "missing_rate": float(df[col].isna().mean()),
            "non_null_count": int(df[col].notna().sum()),
        }
    return summary


def determine_mode(df: pd.DataFrame, config: BenchmarkConfig) -> str:
    if df.empty or df[TARGET_COLUMNS].dropna(how="all").shape[0] < config.min_rows_for_training:
        return "zero_shot"
    if df[TARGET_COLUMNS].dropna(how="all").shape[0] < max(config.min_rows_for_training * 2, 500):
        return "hybrid"
    return "train"


def resolve_active_targets(df: pd.DataFrame, config: BenchmarkConfig) -> Tuple[List[str], List[Dict[str, Any]]]:
    requested = list(dict.fromkeys((config.targets or []) + (config.optional_targets or [])))
    active: List[str] = []
    skipped: List[Dict[str, Any]] = []
    for target in requested:
        if target not in df.columns:
            skipped.append({"target": target, "reason": "Target column absent"})
            continue
        non_null = int(df[target].notna().sum())
        if non_null < config.min_rows_for_training:
            skipped.append({"target": target, "reason": f"Too few non-null rows ({non_null})"})
            continue
        active.append(target)
    return active, skipped


def benchmark(
    config: BenchmarkConfig,
    logger: logging.Logger,
    cleaned_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    if cleaned_df is None:
        cleaned_path = config.processed_root / "cleaned_dataset.parquet"
        if cleaned_path.exists():
            try:
                cleaned_df = pd.read_parquet(cleaned_path)
            except Exception:
                cleaned_df = pd.read_csv(cleaned_path.with_suffix(".csv"))
        else:
            cleaned_df = pd.DataFrame()

    mode = determine_mode(cleaned_df, config)
    logger.info("Selected mode: %s", mode)

    if cleaned_df.empty:
        report = {"mode": mode, "reason": "No cleaned dataset available.", "leaderboard": []}
        safe_json_dump(report, config.outputs_root / "metrics" / "benchmark_summary.json")
        return report

    cleaned_df = cleaned_df.copy()
    cleaned_df["timestamp_utc"] = ensure_utc_datetime(cleaned_df["timestamp_utc"])
    cleaned_df = cleaned_df.dropna(subset=["timestamp_utc"]).sort_values(["station_id", "timestamp_utc"], kind="mergesort")

    if mode == "zero_shot":
        logger.warning("Zero-shot mode selected. Classical model training will be skipped.")
        summary = {"mode": mode, "reason": "Insufficient historical truth for training.", "leaderboard": []}
        safe_json_dump(summary, config.outputs_root / "metrics" / "benchmark_summary.json")
        return summary

    metrics_frames: List[pd.DataFrame] = []
    holdout_frames: List[pd.DataFrame] = []
    per_model_metrics: List[pd.DataFrame] = []
    all_artifacts: Dict[str, Dict[str, Any]] = {}
    feature_examples: Dict[str, List[str]] = {}
    skipped: List[Dict[str, Any]] = []
    active_targets, target_skips = resolve_active_targets(cleaned_df, config)
    skipped.extend(target_skips)
    logger.info("Active targets: %s", ", ".join(active_targets) if active_targets else "none")
    if not active_targets:
        summary = {"mode": mode, "reason": "No targets met coverage threshold.", "leaderboard": [], "skipped": skipped}
        safe_json_dump(summary, config.outputs_root / "metrics" / "benchmark_summary.json")
        return summary

    for target in active_targets:
        for horizon in config.horizons:
            fold_df, holdout_df, artifact, summary_df, sup_df = benchmark_one_target_horizon(
                df=cleaned_df,
                target=target,
                horizon_hours=horizon,
                config=config,
                logger=logger,
            )
            if summary_df.empty:
                skipped.append({"target": target, "horizon_hours": horizon, "reason": artifact.get("reason", "unknown")})
                continue
            metrics_frames.append(fold_df)
            holdout_frames.append(holdout_df)
            per_model_metrics.append(summary_df)
            all_artifacts[f"{target}_{horizon}h"] = artifact
            feature_examples[f"{target}_{horizon}h"] = artifact.get("feature_cols", [])[:25]
            save_model_artifact(artifact, config.outputs_root / "models" / f"model_{target}_{horizon}h.json")

            try:
                best_model_name = artifact.get("best_model_name")
                feature_cols = artifact.get("feature_cols", [])
                train_df, hold_df, _ = time_series_splits(sup_df, config.cv_splits, config.holdout_fraction)
                if not hold_df.empty:
                    preds, fitted, status = fit_predict_model(
                        model_name=best_model_name,
                        train_df=train_df,
                        test_df=hold_df,
                        feature_cols=feature_cols,
                        target=target,
                        random_state=config.random_state,
                    )
                    actual = hold_df["y"].to_numpy()
                    residuals = actual - preds
                    plot_actual_vs_predicted(
                        actual,
                        preds,
                        config.outputs_root / "plots" / f"actual_vs_predicted_{target}_{horizon}h.png",
                        title=f"{target} @ +{horizon}h | {best_model_name}",
                    )
                    plot_residuals(
                        residuals,
                        config.outputs_root / "plots" / f"residuals_{target}_{horizon}h.png",
                        title=f"Residuals {target} @ +{horizon}h | {best_model_name}",
                    )
                    if fitted is not None:
                        fi = extract_feature_importance(fitted, feature_cols)
                        if fi is not None and not fi.empty:
                            plot_feature_importance(
                                fi,
                                config.outputs_root / "plots" / f"feature_importance_{target}_{horizon}h.png",
                                title=f"Feature Importance {target} @ +{horizon}h | {best_model_name}",
                            )
            except Exception as exc:
                logger.warning("Could not create plots for %s %sh: %s", target, horizon, exc)

    metrics_fold = pd.concat(metrics_frames, ignore_index=True, sort=False) if metrics_frames else pd.DataFrame()
    metrics_holdout = pd.concat(holdout_frames, ignore_index=True, sort=False) if holdout_frames else pd.DataFrame()
    metrics_model = pd.concat(per_model_metrics, ignore_index=True, sort=False) if per_model_metrics else pd.DataFrame()
    leaderboard = rank_models(metrics_model)

    if not metrics_fold.empty:
        write_dataframe(metrics_fold, config.outputs_root / "metrics" / "metrics_per_fold.csv")
    if not metrics_holdout.empty:
        write_dataframe(metrics_holdout, config.outputs_root / "metrics" / "metrics_holdout.csv")
    if not leaderboard.empty:
        write_dataframe(leaderboard, config.outputs_root / "metrics" / "leaderboard.csv")
        summary_by_target_horizon = leaderboard.sort_values(["target", "horizon_hours", "aggregated_rank"]).groupby(
            ["target", "horizon_hours"], as_index=False
        ).first()
        write_dataframe(summary_by_target_horizon, config.outputs_root / "metrics" / "metrics_summary.csv")
        plot_leaderboard(leaderboard, config.outputs_root / "plots" / "leaderboard_summary.png", title="Model leaderboard by target/horizon")
        plot_per_horizon_error(leaderboard, config.outputs_root / "plots" / "per_horizon_error.png", title="CV RMSE by horizon")
    else:
        summary_by_target_horizon = pd.DataFrame()

    report = {
        "mode": mode,
        "selected_at_utc": now_utc_iso(),
        "n_rows": int(len(cleaned_df)),
        "n_stations": int(cleaned_df["station_id"].nunique(dropna=True)) if "station_id" in cleaned_df.columns else 0,
        "targets": config.targets,
        "active_targets": active_targets,
        "horizons": config.horizons,
        "skipped": skipped,
        "leaderboard": leaderboard.to_dict(orient="records") if not leaderboard.empty else [],
        "best_models": summary_by_target_horizon.to_dict(orient="records") if not summary_by_target_horizon.empty else [],
        "feature_examples": feature_examples,
        "artifacts": list(all_artifacts.keys()),
    }
    safe_json_dump(report, config.outputs_root / "metrics" / "benchmark_summary.json")
    safe_json_dump(
        {"mode": mode, "best_models": report["best_models"], "all_artifacts": {k: v["best_model_name"] for k, v in all_artifacts.items()}},
        config.outputs_root / "models" / "model_registry.json",
    )
    return report


def load_model_from_registry(model_path: Path) -> Tuple[Optional[Any], Dict[str, Any]]:
    if not model_path.exists():
        return None, {}
    meta = safe_read_json(model_path, default={}) or {}
    model_file = meta.get("model_file")
    if model_file is None or joblib is None:
        return None, meta
    artifact_path = model_path.parent / model_file
    if not artifact_path.exists():
        return None, meta
    try:
        return joblib.load(artifact_path), meta
    except Exception as exc:
        LOGGER.warning("Could not load model artifact %s: %s", artifact_path, exc)
        return None, meta


def build_latest_feature_rows(cleaned_df: pd.DataFrame, config: BenchmarkConfig, logger: logging.Logger) -> pd.DataFrame:
    if cleaned_df.empty:
        return pd.DataFrame()
    history = cleaned_df[cleaned_df["forecast_valid_time_utc"].isna()].copy() if "forecast_valid_time_utc" in cleaned_df.columns else cleaned_df.copy()
    work = history.sort_values(["station_id", "timestamp_utc"], kind="mergesort")
    work = add_calendar_features(work)
    work = add_group_lag_features(work, "station_id", TARGET_COLUMNS, config.lags, config.rolling_windows)
    latest_rows: List[pd.Series] = []
    for station_id, station_df in work.groupby("station_id", dropna=False):
        if station_df.empty:
            continue
        latest_rows.append(station_df.iloc[-1].copy())
    if not latest_rows:
        return pd.DataFrame()
    latest_df = pd.DataFrame(latest_rows)
    latest_df["origin_time"] = pd.to_datetime(latest_df["timestamp_utc"], errors="coerce")
    latest_df["label_time"] = latest_df["origin_time"]
    latest_df["feature_missingness"] = latest_df.isna().mean(axis=1)
    latest_df["missingness_flag"] = (latest_df["feature_missingness"] > 0.4).astype(int)
    return latest_df


def forecast(config: BenchmarkConfig, logger: logging.Logger) -> Dict[str, Any]:
    cleaned_path = config.processed_root / "cleaned_dataset.parquet"
    if cleaned_path.exists():
        try:
            cleaned_df = pd.read_parquet(cleaned_path)
        except Exception:
            cleaned_df = pd.read_csv(cleaned_path.with_suffix(".csv"))
    else:
        logger.warning("No cleaned dataset found at %s", cleaned_path)
        return {"status": "skipped", "reason": "No cleaned dataset"}
    registry_path = config.outputs_root / "models" / "model_registry.json"
    registry = safe_read_json(registry_path, default={}) or {}
    best_models = registry.get("best_models", [])
    if not best_models:
        logger.warning("No trained models found. Run benchmark first.")
        return {"status": "skipped", "reason": "No trained models"}
    latest_df = build_latest_feature_rows(cleaned_df, config, logger)
    if latest_df.empty:
        return {"status": "skipped", "reason": "No inference rows"}

    predictions: List[Dict[str, Any]] = []
    for best in best_models:
        target = best["target"]
        horizon = int(best["horizon_hours"])
        model_name = best["model_name"]
        model_meta_path = config.outputs_root / "models" / f"model_{target}_{horizon}h.json"
        model, meta = load_model_from_registry(model_meta_path)
        feature_cols = meta.get("metadata", {}).get("feature_cols", []) or best.get("feature_cols", [])
        if not feature_cols:
            logger.warning("Missing feature columns for %s/%sh", target, horizon)
            continue
        infer_rows = latest_df.copy()
        infer_rows["label_time"] = infer_rows["origin_time"] + pd.to_timedelta(horizon, unit="h")
        infer_rows = add_forecast_covariates_for_samples(infer_rows, cleaned_df, logger)
        infer_rows["forecast_issue_time_utc"] = pd.to_datetime(infer_rows["origin_time"], errors="coerce")
        infer_rows["forecast_valid_time_utc"] = infer_rows["forecast_issue_time_utc"] + pd.to_timedelta(horizon, unit="h")
        infer_rows["lead_hours"] = horizon
        infer_rows["horizon_hours"] = horizon
        infer_rows["target_name"] = target
        X = infer_rows[list(feature_cols)].apply(pd.to_numeric, errors="coerce")
        if model is None:
            if model_name == "naive":
                pred_values = infer_rows[f"{target}_lag_1h"] if f"{target}_lag_1h" in infer_rows.columns else infer_rows[target]
            else:
                pred_values = infer_rows[f"{target}_lag_24h"] if f"{target}_lag_24h" in infer_rows.columns else infer_rows[target]
            y_pred = pd.to_numeric(pred_values, errors="coerce").to_numpy(dtype="float64")
        else:
            try:
                y_pred = np.asarray(model.predict(X), dtype="float64")
            except Exception as exc:
                logger.warning("Prediction failed for %s/%sh: %s", target, horizon, exc)
                continue
        for idx, row in infer_rows.iterrows():
            pos = list(infer_rows.index).index(idx)
            predictions.append(
                {
                    "unique_id": row.get("unique_id", row.get("station_id")),
                    "city_name": row.get("city_name"),
                    "station_id": row.get("station_id"),
                    "forecast_issue_time_utc": row.get("forecast_issue_time_utc"),
                    "forecast_valid_time_utc": row.get("forecast_valid_time_utc"),
                    "lead_hours": horizon,
                    "target": target,
                    "model_name": model_name,
                    "prediction": float(y_pred[pos]) if np.isfinite(y_pred[pos]) else np.nan,
                }
            )
    pred_df = pd.DataFrame(predictions)
    if pred_df.empty:
        return {"status": "skipped", "reason": "No predictions produced"}
    pred_df = pred_df.sort_values(["station_id", "target", "lead_hours"]).reset_index(drop=True)
    write_dataframe(pred_df, config.outputs_root / "predictions" / "forecast.csv")
    safe_json_dump(pred_df.to_dict(orient="records"), config.outputs_root / "predictions" / "forecast.json")
    return {"status": "ok", "n_predictions": int(len(pred_df))}


def generate_report(
    config: BenchmarkConfig,
    source_report: Dict[str, Any],
    cleaned_df: pd.DataFrame,
    benchmark_summary: Dict[str, Any],
    logger: logging.Logger,
) -> Path:
    report_path = config.outputs_root / "reports" / "report.md"
    leaderboard_path = config.outputs_root / "metrics" / "leaderboard.csv"
    leaderboard_df = pd.read_csv(leaderboard_path) if leaderboard_path.exists() else pd.DataFrame()
    model_registry = safe_read_json(config.outputs_root / "models" / "model_registry.json", default={}) or {}
    available_sources: List[str] = []
    if isinstance(source_report, dict):
        for src, meta in source_report.items():
            if isinstance(meta, dict) and "files_found" in meta:
                available_sources.append(f"- {src}: {meta.get('files_found', 0)} files")
            elif src == "downloads" and isinstance(meta, dict):
                available_sources.append(f"- downloads: {', '.join(meta.keys())}")
            elif src == "manifest" and isinstance(meta, dict):
                available_sources.append("- manifest: created")
            elif isinstance(meta, list):
                available_sources.append(f"- {src}: {len(meta)} items")
            else:
                available_sources.append(f"- {src}: available")
    else:
        available_sources.append("- No source manifest available")
    setup_manifest = safe_read_json(config.raw_root / "metadata" / "setup_manifest.json", default={}) or {}
    lines = [
        "# Weather Benchmark Report",
        "",
        f"- Generated at: {now_utc_iso()}",
        f"- Selected mode: `{benchmark_summary.get('mode', 'unknown')}`",
        "",
        "## Data Sources Found",
        *available_sources,
        "",
        "## What Was Auto-Downloaded",
    ]
    if config.noaa_station_ids and config.noaa_years:
        lines.append("- NOAA ISD download was attempted if network access was available.")
    else:
        lines.append("- NOAA ISD auto-download was not requested in this run.")
    if setup_manifest:
        lines.append("- Data directories were created successfully.")
    lines.extend(
        [
            "",
            "## What Requires Manual Placement",
            "- Kazhydromet files should be placed in `data/raw/kazhydromet/` as CSV, XLSX, or Parquet.",
            "- ERA5-Land files can be placed in `data/raw/era5_land/` if you are not using CDS API download.",
            "- GFS files can be placed in `data/raw/gfs/` if you want external forecast covariates.",
            "",
            "## Coverage Summary",
            f"- Rows in cleaned dataset: {len(cleaned_df):,}",
            f"- Unique stations: {cleaned_df['station_id'].nunique(dropna=True) if 'station_id' in cleaned_df.columns else 0}",
            f"- Unique timestamps: {cleaned_df['timestamp_utc'].nunique(dropna=True) if 'timestamp_utc' in cleaned_df.columns else 0}",
            "",
            "## Missing Values Summary",
        ]
    )
    missing_summary = summarize_missingness(cleaned_df)
    if missing_summary:
        for col, meta in missing_summary.items():
            lines.append(f"- {col}: missing rate {meta['missing_rate']:.3f} ({meta['non_null_count']} non-null)")
    else:
        lines.append("- No data available.")
    lines.extend(
        [
            "",
            "## Selected Mode",
            f"- `{benchmark_summary.get('mode', 'unknown')}`",
            "",
            "## Targets Available",
        ]
    )
    available_targets = benchmark_summary.get("active_targets") or [
        t for t in TARGET_COLUMNS if t in cleaned_df.columns and cleaned_df[t].notna().any()
    ]
    if available_targets:
        lines.extend([f"- {t}" for t in available_targets])
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Validation Protocol",
            "- Final holdout uses the tail of the time line.",
            "- CV uses expanding-window splits on label time.",
            "- No random split is used anywhere.",
            "- Direct forecasting is trained separately per target and horizon.",
            "",
            "## Model Roster",
            "- Naive baseline",
            "- Seasonal naive baseline",
            "- Ridge regression",
            "- LightGBM if installed",
            "- XGBoost if installed",
            "- CatBoost if installed",
            "",
            "## Skipped Models",
        ]
    )
    skipped = benchmark_summary.get("skipped", [])
    if skipped:
        for item in skipped:
            lines.append(f"- {item}")
    else:
        lines.append("- None")
    lines.extend(["", "## Leaderboard"])
    if not leaderboard_df.empty:
        show_cols = [
            c
            for c in [
                "target",
                "horizon_hours",
                "model_name",
                "cv_mae",
                "cv_rmse",
                "cv_smape",
                "cv_r2",
                "holdout_mae",
                "holdout_rmse",
                "holdout_smape",
                "holdout_r2",
                "aggregated_rank",
            ]
            if c in leaderboard_df.columns
        ]
        lines.append("")
        lines.append(dataframe_to_markdown(leaderboard_df[show_cols], max_rows=30))
    else:
        lines.append("- No leaderboard was produced.")
    lines.extend(
        [
            "",
            "## Best Model Selection",
        ]
    )
    best_models = benchmark_summary.get("best_models", [])
    if best_models:
        for row in best_models:
            cv_rmse_val = row.get("cv_rmse")
            cv_rmse_text = f"{cv_rmse_val:.4f}" if isinstance(cv_rmse_val, (int, float)) and np.isfinite(cv_rmse_val) else "n/a"
            lines.append(f"- {row.get('target')} / +{row.get('horizon_hours')}h -> {row.get('model_name')} (CV RMSE={cv_rmse_text})")
    else:
        lines.append("- No best models available.")
    lines.extend(
        [
            "",
            "## Caveats",
            "- Unit conversions for some legacy source formats are heuristic and should be reviewed against source metadata.",
            "- Optional external forecast covariates are only used when they can be joined leak-free.",
            "- Chronos-2 is optional and only reported if the package is installed.",
            "",
            "## Next Steps",
            "- Add more stations or longer history.",
            "- Inspect the plots in `outputs/plots/`.",
            "- Review any source-specific column mappings for your local files.",
            "",
            "## Model Registry",
            f"- {json.dumps(model_registry, ensure_ascii=False)[:4000]}",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote report to %s", report_path)
    return report_path


def build_dataset(config: BenchmarkConfig, logger: logging.Logger) -> Dict[str, Any]:
    config.ensure_dirs()
    combined, source_report = load_source_frames(config, logger)
    if combined.empty:
        logger.warning("No raw files were found in the expected directories.")
        cleaned = pd.DataFrame(columns=IDENTITY_COLUMNS + TARGET_COLUMNS + FORECAST_META_COLUMNS + FORECAST_FEATURE_COLUMNS + QUALITY_COLUMNS)
    else:
        cleaned = aggregate_to_hourly(combined, logger)
    cleaned = cleaned.copy()
    cleaned["timestamp_utc"] = ensure_utc_datetime(cleaned["timestamp_utc"]) if "timestamp_utc" in cleaned.columns else pd.NaT
    if "station_id" in cleaned.columns:
        cleaned["unique_id"] = cleaned.get("unique_id", cleaned["station_id"]).astype(str)
    else:
        cleaned["unique_id"] = cleaned.get("unique_id", "unknown").astype(str)
    cleaned["missingness_flag"] = (
        cleaned[[c for c in TARGET_COLUMNS if c in cleaned.columns]].isna().any(axis=1).astype(int)
        if any(c in cleaned.columns for c in TARGET_COLUMNS)
        else 0
    )
    cleaned["is_imputed"] = cleaned.get("is_imputed", 0)
    cleaned["is_observed"] = cleaned.get("is_observed", 1)
    cleaned = cleaned.sort_values(["station_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    parquet_path = config.processed_root / "cleaned_dataset.parquet"
    csv_path = config.processed_root / "cleaned_dataset.csv"
    try:
        cleaned.to_parquet(parquet_path, index=False)
        logger.info("Saved cleaned dataset to %s", parquet_path)
    except Exception as exc:
        logger.warning("Could not save parquet (%s); saving CSV instead.", exc)
        cleaned.to_csv(csv_path, index=False)
    write_dataframe(cleaned, csv_path)
    manifest = {
        "built_at_utc": now_utc_iso(),
        "n_rows": int(len(cleaned)),
        "n_columns": int(len(cleaned.columns)),
        "sources": source_report,
        "missingness": summarize_missingness(cleaned),
        "columns": list(cleaned.columns),
    }
    safe_json_dump(manifest, config.processed_root / "dataset_manifest.json")
    return {"cleaned_rows": int(len(cleaned)), "source_report": source_report, "manifest": manifest}


def setup_data(config: BenchmarkConfig, logger: logging.Logger) -> Dict[str, Any]:
    manifest = setup_data_directories(config)
    logger.info("Created/verified data and outputs directories.")
    download_report = {"noaa_isd": None, "era5_land": None, "gfs": None}
    if config.noaa_station_ids and config.noaa_years:
        download_report["noaa_isd"] = download_noaa_isd(config.noaa_station_ids, config.noaa_years, config.raw_root / "noaa_isd", logger)
    else:
        download_report["noaa_isd"] = {"note": "No station ids/years passed, so NOAA download was skipped."}
    download_report["era5_land"] = download_era5_land_if_configured(config, logger)
    download_report["gfs"] = (
        {"available": False, "reason": "Optional GFS downloader is not enabled in this MVP; place local files in data/raw/gfs."}
        if config.download_gfs
        else {"note": "GFS download not requested."}
    )
    source_report = {
        "manifest": manifest,
        "downloads": download_report,
        "next_steps": [
            "Place Kazhydromet files into data/raw/kazhydromet/",
            "Place ERA5-Land files into data/raw/era5_land/ if using local mode",
            "Place GFS files into data/raw/gfs/ if using local covariates",
            "Run: python weather_benchmark.py build_dataset",
        ],
    }
    safe_json_dump(source_report, config.raw_root / "metadata" / "setup_report.json")
    return source_report


def all_pipeline(config: BenchmarkConfig, logger: logging.Logger) -> Dict[str, Any]:
    setup_info = setup_data(config, logger)
    build_info = build_dataset(config, logger)
    cleaned_path = config.processed_root / "cleaned_dataset.parquet"
    cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else pd.DataFrame()
    benchmark_summary = benchmark(config, logger, cleaned_df=cleaned)
    forecast_summary = forecast(config, logger)
    return {"setup": setup_info, "build": build_info, "benchmark": benchmark_summary, "forecast": forecast_summary}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weather_benchmark.py",
        description="One-file meteorological forecasting benchmark for hackathon MVPs.",
    )
    parser.add_argument("command", choices=["setup_data", "build_dataset", "benchmark", "forecast", "all"])
    parser.add_argument("--data-root", default="data", help="Root folder for raw and processed data.")
    parser.add_argument("--outputs-root", default="outputs", help="Root folder for metrics, models, plots, and reports.")
    parser.add_argument("--horizons", default="6,12,24,48", help="Comma-separated forecast horizons in hours.")
    parser.add_argument("--targets", default="temperature_2m,precipitation_1h,wind_speed_10m", help="Comma-separated targets to train.")
    parser.add_argument("--optional-targets", default="relative_humidity_2m,surface_pressure", help="Comma-separated optional targets to include if available.")
    parser.add_argument("--noaa-station-ids", default="", help="Comma-separated NOAA station ids.")
    parser.add_argument("--noaa-years", default="", help="Comma-separated NOAA years.")
    parser.add_argument("--cv-splits", type=int, default=DEFAULT_CV_SPLITS)
    parser.add_argument("--holdout-fraction", type=float, default=DEFAULT_HOLDOUT_FRACTION)
    parser.add_argument("--min-rows-for-training", type=int, default=DEFAULT_MIN_ROWS)
    parser.add_argument("--download-gfs", action="store_true", help="Enable optional GFS download hook.")
    parser.add_argument("--quiet", action="store_true", help="Reduce console logging.")
    return parser


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        data_root=Path(args.data_root),
        outputs_root=Path(args.outputs_root),
        horizons=parse_int_list(args.horizons) or DEFAULT_HORIZONS.copy(),
        targets=parse_str_list(args.targets) or MANDATORY_TARGETS.copy(),
        optional_targets=parse_str_list(args.optional_targets),
        cv_splits=max(1, int(args.cv_splits)),
        holdout_fraction=float(args.holdout_fraction),
        min_rows_for_training=int(args.min_rows_for_training),
        noaa_station_ids=parse_str_list(args.noaa_station_ids),
        noaa_years=parse_int_list(args.noaa_years),
        download_gfs=bool(args.download_gfs),
        verbose=not bool(args.quiet),
    )


def run_command(config: BenchmarkConfig, command: str, logger: logging.Logger) -> Dict[str, Any]:
    if command == "setup_data":
        return setup_data(config, logger)
    if command == "build_dataset":
        return build_dataset(config, logger)
    if command == "benchmark":
        cleaned_path = config.processed_root / "cleaned_dataset.parquet"
        cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else pd.DataFrame()
        return benchmark(config, logger, cleaned_df=cleaned)
    if command == "forecast":
        return forecast(config, logger)
    if command == "all":
        return all_pipeline(config, logger)
    raise ValueError(f"Unknown command: {command}")


def print_next_steps(result: Dict[str, Any], logger: logging.Logger) -> None:
    logger.info("Pipeline result summary: %s", json.dumps(result, ensure_ascii=False, default=str)[:2000])
    logger.info("Next steps:")
    logger.info("1) Put raw files into the relevant data/raw subfolders.")
    logger.info("2) Run build_dataset, then benchmark, then forecast.")
    logger.info("3) Inspect outputs/metrics/, outputs/plots/, and outputs/reports/report.md.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    config.ensure_dirs()
    global LOGGER
    LOGGER = setup_logging(config.outputs_root / "logs" / "run.log", verbose=config.verbose)
    LOGGER.info("Starting weather benchmark with command=%s", args.command)
    LOGGER.info("Data root: %s", config.data_root.resolve())
    LOGGER.info("Outputs root: %s", config.outputs_root.resolve())
    try:
        result = run_command(config, args.command, LOGGER)
        if args.command in {"benchmark", "all"}:
            cleaned_path = config.processed_root / "cleaned_dataset.parquet"
            cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else pd.DataFrame()
            source_report = safe_read_json(config.raw_root / "metadata" / "setup_report.json", default={}) or {}
            benchmark_summary = safe_read_json(config.outputs_root / "metrics" / "benchmark_summary.json", default={}) or result
            generate_report(config, source_report, cleaned, benchmark_summary, LOGGER)
        elif args.command == "build_dataset":
            cleaned_path = config.processed_root / "cleaned_dataset.parquet"
            cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else pd.DataFrame()
            source_report = safe_read_json(config.raw_root / "metadata" / "setup_report.json", default={}) or {}
            benchmark_summary = {"mode": determine_mode(cleaned, config), "skipped": []}
            generate_report(config, source_report, cleaned, benchmark_summary, LOGGER)
        print_next_steps(result if isinstance(result, dict) else {"status": "ok"}, LOGGER)
        return 0
    except Exception as exc:
        LOGGER.exception("Fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
