#!/usr/bin/env python3
"""
Download NOAA NCEI Global Hourly / ISD station-level hourly observations.

Practical one-file script:
- downloads official station history and inventory files
- filters stations by station ids / country / bbox / inventory coverage
- downloads station-year CSVs from NCEI Access Data Service
- merges observations into a single dataset
- saves station metadata and a JSON manifest
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


HISTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
INVENTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-inventory.csv"
API_BASE_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
DATASET_NAME = "global-hourly"

RAW_DIRNAME = "noaa_global_hourly"
PROCESSED_DIRNAME = "noaa_global_hourly"


@dataclass
class DownloadConfig:
    out_dir: Path = Path("./data")
    station_ids: List[str] = field(default_factory=list)
    country_code: Optional[str] = None
    min_year: Optional[int] = None
    max_year: Optional[int] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    max_stations: int = 20
    skip_existing: bool = False
    output_format: str = "parquet"
    timeout_seconds: int = 90
    retry_total: int = 5
    retry_backoff: float = 1.0
    verbose: bool = True

    @property
    def data_root(self) -> Path:
        return self.out_dir

    @property
    def raw_root(self) -> Path:
        return self.data_root / "raw" / RAW_DIRNAME

    @property
    def processed_root(self) -> Path:
        return self.data_root / "processed" / PROCESSED_DIRNAME

    @property
    def history_dir(self) -> Path:
        return self.raw_root / "history"

    @property
    def inventory_dir(self) -> Path:
        return self.raw_root / "inventory"

    @property
    def station_year_dir(self) -> Path:
        return self.raw_root / "station_year"

    @property
    def logs_dir(self) -> Path:
        return Path("outputs") / "logs"

    def ensure_dirs(self) -> None:
        for path in [
            self.history_dir,
            self.inventory_dir,
            self.station_year_dir,
            self.processed_root,
            self.logs_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


def setup_logging(log_path: Path, verbose: bool = True) -> logging.Logger:
    logger = logging.getLogger("noaa_global_hourly")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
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
    return logger


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_station_ids(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    items = [x.strip() for x in raw.replace(";", ",").split(",")]
    return [x for x in items if x]


def parse_bbox(raw: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox must have four comma-separated values: min_lon,min_lat,max_lon,max_lat")
    return float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])


def safe_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def normalize_col(name: str) -> str:
    name = name.strip().lower()
    name = name.replace(" ", "_").replace("-", "_")
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def write_table(df: pd.DataFrame, path: Path, fmt: str = "parquet") -> Path:
    ensure_parent(path)
    if fmt.lower() == "csv":
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path
    try:
        parquet_path = path.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception:
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def build_session(cfg: DownloadConfig) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=cfg.retry_total,
        connect=cfg.retry_total,
        read=cfg.retry_total,
        status=cfg.retry_total,
        backoff_factor=cfg.retry_backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "weather-hackathon-downloader/1.0 (+https://www.ncei.noaa.gov/)",
            "Accept": "text/csv,application/csv,text/plain,*/*",
        }
    )
    return session


def download_text_file(session: requests.Session, url: str, destination: Path, logger: logging.Logger) -> bool:
    ensure_parent(destination)
    try:
        response = session.get(url, timeout=90)
        if response.status_code >= 400:
            logger.warning("Failed to download %s (HTTP %s)", url, response.status_code)
            return False
        destination.write_bytes(response.content)
        logger.info("Downloaded %s -> %s", url, destination)
        return True
    except Exception as exc:
        logger.warning("Download error for %s: %s", url, exc)
        return False


def fetch_csv(session: requests.Session, url: str, destination: Path, logger: logging.Logger) -> Optional[pd.DataFrame]:
    if destination.exists():
        try:
            return pd.read_csv(destination)
        except Exception:
            pass
    ok = download_text_file(session, url, destination, logger)
    if not ok:
        return None
    try:
        return pd.read_csv(destination)
    except Exception as exc:
        logger.warning("Could not parse CSV %s: %s", destination, exc)
        return None


def station_id_from_parts(usaf: Any, wban: Any) -> str:
    usaf_s = str(usaf).strip().replace(".0", "")
    wban_s = str(wban).strip().replace(".0", "")
    usaf_s = usaf_s.zfill(6) if usaf_s else ""
    wban_s = wban_s.zfill(5) if wban_s else "99999"
    return f"{usaf_s}{wban_s}"


def parse_lat_lon(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def parse_year_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [normalize_col(c) for c in out.columns]
    return out


def load_history_inventory(cfg: DownloadConfig, session: requests.Session, logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    history_path = cfg.history_dir / "isd-history.csv"
    inventory_path = cfg.inventory_dir / "isd-inventory.csv"
    history = fetch_csv(session, HISTORY_URL, history_path, logger)
    inventory = fetch_csv(session, INVENTORY_URL, inventory_path, logger)
    if history is None:
        history = pd.DataFrame()
    if inventory is None:
        inventory = pd.DataFrame()
    return history, inventory


def prepare_history_df(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return history.copy()
    out = history.copy()
    out.columns = [normalize_col(c) for c in out.columns]
    rename_map = {
        "usaf": "usaf",
        "wban": "wban",
        "station_name": "station_name",
        "ctry": "country_code",
        "state": "state",
        "icao": "icao",
        "lat": "latitude",
        "lon": "longitude",
        "elev_m": "elevation_m",
        "begin": "begin_yyyymmdd",
        "end": "end_yyyymmdd",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})
    if "usaf" in out.columns and "wban" in out.columns:
        out["station_id"] = [station_id_from_parts(u, w) for u, w in zip(out["usaf"], out["wban"])]
    else:
        out["station_id"] = pd.NA
    if "latitude" in out.columns:
        out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    if "longitude" in out.columns:
        out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    if "elevation_m" in out.columns:
        out["elevation_m"] = pd.to_numeric(out["elevation_m"], errors="coerce")
    for col in ["begin_yyyymmdd", "end_yyyymmdd"]:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col].astype(str), errors="coerce", format="%Y%m%d")
    return out


def prepare_inventory_df(inventory: pd.DataFrame) -> pd.DataFrame:
    if inventory.empty:
        return inventory.copy()
    out = inventory.copy()
    out.columns = [normalize_col(c) for c in out.columns]
    if "usaf" in out.columns and "wban" in out.columns:
        out["station_id"] = [station_id_from_parts(u, w) for u, w in zip(out["usaf"], out["wban"])]
    else:
        out["station_id"] = pd.NA
    for col in ["year", "month", "hours"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def infer_year_coverage(inv: pd.DataFrame, station_id: str) -> Tuple[Optional[int], Optional[int], int]:
    if inv.empty or "station_id" not in inv.columns:
        return None, None, 0
    subset = inv[inv["station_id"] == station_id].copy()
    if subset.empty:
        return None, None, 0
    if "year" in subset.columns and subset["year"].notna().any():
        years = subset["year"].dropna().astype(int)
        return int(years.min()), int(years.max()), int(years.nunique())
    if {"begin_yyyymmdd", "end_yyyymmdd"}.issubset(subset.columns):
        years = pd.concat(
            [
                subset["begin_yyyymmdd"].dt.year.rename("begin_year"),
                subset["end_yyyymmdd"].dt.year.rename("end_year"),
            ],
            axis=1,
        )
        y1 = int(years.min().min()) if years.notna().any().any() else None
        y2 = int(years.max().max()) if years.notna().any().any() else None
        if y1 is not None and y2 is not None:
            return y1, y2, int(len(subset))
    return None, None, int(len(subset))


def filter_stations(
    history: pd.DataFrame,
    inventory: pd.DataFrame,
    cfg: DownloadConfig,
) -> pd.DataFrame:
    hist = prepare_history_df(history)
    inv = prepare_inventory_df(inventory)

    if hist.empty:
        return pd.DataFrame(columns=["station_id"])

    selected = hist.copy()
    if cfg.station_ids:
        wanted = {sid.strip() for sid in cfg.station_ids}
        selected = selected[selected["station_id"].isin(wanted)].copy()
    elif cfg.country_code:
        cc = cfg.country_code.strip().upper()
        if "country_code" in selected.columns:
            selected = selected[selected["country_code"].astype(str).str.upper() == cc].copy()

    if cfg.bbox is not None:
        min_lon, min_lat, max_lon, max_lat = cfg.bbox
        if "latitude" in selected.columns:
            selected = selected[
                selected["latitude"].between(min_lat, max_lat, inclusive="both")
                & selected["longitude"].between(min_lon, max_lon, inclusive="both")
            ].copy()

    if cfg.min_year is not None or cfg.max_year is not None:
        coverage_records: List[Dict[str, Any]] = []
        for sid in selected["station_id"].dropna().astype(str).unique():
            y1, y2, n = infer_year_coverage(inv, sid)
            coverage_records.append({"station_id": sid, "inventory_year_min": y1, "inventory_year_max": y2, "inventory_rows": n})
        coverage_df = pd.DataFrame(coverage_records)
        selected = selected.merge(coverage_df, on="station_id", how="left")
        if cfg.min_year is not None:
            selected = selected[
                selected["inventory_year_max"].isna() | (selected["inventory_year_max"] >= int(cfg.min_year))
            ].copy()
        if cfg.max_year is not None:
            selected = selected[
                selected["inventory_year_min"].isna() | (selected["inventory_year_min"] <= int(cfg.max_year))
            ].copy()

    selected = selected.drop_duplicates(subset=["station_id"]).copy()
    if cfg.max_stations and len(selected) > cfg.max_stations:
        if "inventory_year_max" in selected.columns:
            selected = selected.sort_values(
                ["inventory_year_max", "inventory_year_min", "station_id"],
                ascending=[False, False, True],
                na_position="last",
            ).head(cfg.max_stations)
        else:
            selected = selected.sort_values(["station_id"]).head(cfg.max_stations)

    selected = selected.reset_index(drop=True)
    return selected


def global_hourly_url(station_id: str, year: int) -> str:
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    params = {
        "dataset": DATASET_NAME,
        "stations": station_id,
        "startDate": start,
        "endDate": end,
        "format": "csv",
        "units": "metric",
        "includeAttributes": "true",
        "includeStationName": "true",
        "includeStationLocation": "true",
    }
    return f"{API_BASE_URL}?{urlencode(params)}"


def year_list(cfg: DownloadConfig) -> List[int]:
    if cfg.min_year is not None and cfg.max_year is not None:
        return list(range(int(cfg.min_year), int(cfg.max_year) + 1))
    if cfg.min_year is not None:
        return [int(cfg.min_year)]
    if cfg.max_year is not None:
        return [int(cfg.max_year)]
    return [datetime.now().year]


def download_station_year(
    session: requests.Session,
    station_id: str,
    year: int,
    cfg: DownloadConfig,
    logger: logging.Logger,
) -> Tuple[bool, Path, Optional[int]]:
    station_dir = cfg.station_year_dir / station_id
    station_dir.mkdir(parents=True, exist_ok=True)
    out_path = station_dir / f"{station_id}_{year}.csv"
    if cfg.skip_existing and out_path.exists():
        return True, out_path, None
    url = global_hourly_url(station_id, year)
    try:
        response = session.get(url, timeout=cfg.timeout_seconds)
        if response.status_code >= 400:
            logger.warning("Download failed %s/%s (HTTP %s)", station_id, year, response.status_code)
            return False, out_path, response.status_code
        out_path.write_bytes(response.content)
        if out_path.stat().st_size == 0:
            logger.warning("Downloaded empty file for %s/%s", station_id, year)
            return False, out_path, 0
        return True, out_path, response.status_code
    except Exception as exc:
        logger.warning("Download error for %s/%s: %s", station_id, year, exc)
        return False, out_path, None


def parse_observation_file(path: Path, station_id: str, year: int, logger: logging.Logger) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        logger.warning("Could not read observation file %s: %s", path, exc)
        return None
    if df.empty:
        return None
    df = df.copy()
    df.columns = [normalize_col(c) for c in df.columns]

    # Canonical columns.
    if "station" in df.columns:
        df["station_id"] = df["station"].astype(str)
    elif "station_id" not in df.columns:
        df["station_id"] = station_id

    datetime_candidates = [c for c in ["date", "datetime", "timestamp", "valid_time", "observation_time"] if c in df.columns]
    if datetime_candidates:
        df["timestamp_utc"] = pd.to_datetime(df[datetime_candidates[0]], errors="coerce", utc=True)
        df["timestamp_utc"] = df["timestamp_utc"].dt.tz_convert(None)
    else:
        df["timestamp_utc"] = pd.NaT

    if "latitude" not in df.columns:
        for c in ["lat", "station_latitude"]:
            if c in df.columns:
                df["latitude"] = pd.to_numeric(df[c], errors="coerce")
                break
    if "longitude" not in df.columns:
        for c in ["lon", "lng", "station_longitude"]:
            if c in df.columns:
                df["longitude"] = pd.to_numeric(df[c], errors="coerce")
                break
    if "elevation" not in df.columns:
        for c in ["elevation", "elev", "station_elevation"]:
            if c in df.columns:
                df["elevation"] = pd.to_numeric(df[c], errors="coerce")
                break

    # Lightweight, honest field mapping for common NOAA columns.
    def first_match(target: str, patterns: Sequence[str]) -> None:
        if target in df.columns:
            return
        for pattern in patterns:
            matches = [c for c in df.columns if pattern in c]
            if matches:
                df[target] = pd.to_numeric(df[matches[0]].astype(str).str.extract(r"(-?\d+(?:\.\d+)?)", expand=False), errors="coerce")
                return

    first_match("air_temperature_c", ["dry_bulb_temperature", "air_temperature", "temperature", "temp"])
    first_match("wind_speed_m_s", ["wind_speed", "windspeed"])
    first_match("sea_level_pressure_hpa", ["sea_level_pressure", "slp", "pressure"])
    first_match("precipitation_mm", ["precipitation", "precip", "rain"])

    df["source"] = "noaa_global_hourly"
    df["download_year"] = int(year)
    df["download_path"] = str(path)
    return df


def build_station_metadata(
    selected: pd.DataFrame,
    history: pd.DataFrame,
    inventory: pd.DataFrame,
    years: Sequence[int],
) -> pd.DataFrame:
    if selected.empty:
        return pd.DataFrame(
            columns=[
                "station_id",
                "station_name",
                "country_code",
                "state",
                "icao",
                "latitude",
                "longitude",
                "elevation_m",
                "begin_yyyymmdd",
                "end_yyyymmdd",
                "inventory_year_min",
                "inventory_year_max",
                "inventory_rows",
                "years_requested",
                "selected_at_utc",
            ]
        )
    hist = prepare_history_df(history)
    inv = prepare_inventory_df(inventory)
    rows: List[Dict[str, Any]] = []
    for _, row in selected.iterrows():
        sid = str(row.get("station_id"))
        hist_row = hist[hist["station_id"] == sid].head(1)
        inv_min, inv_max, inv_rows = infer_year_coverage(inv, sid)
        info: Dict[str, Any] = {
            "station_id": sid,
            "station_name": row.get("station_name"),
            "country_code": row.get("country_code"),
            "state": row.get("state"),
            "icao": row.get("icao"),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "elevation_m": row.get("elevation_m"),
            "begin_yyyymmdd": row.get("begin_yyyymmdd"),
            "end_yyyymmdd": row.get("end_yyyymmdd"),
            "inventory_year_min": inv_min,
            "inventory_year_max": inv_max,
            "inventory_rows": inv_rows,
            "years_requested": ",".join(map(str, years)),
            "selected_at_utc": now_utc_iso(),
        }
        if not hist_row.empty:
            src = hist_row.iloc[0].to_dict()
            info.setdefault("station_name", src.get("station_name"))
            info.setdefault("country_code", src.get("country_code"))
            info.setdefault("state", src.get("state"))
            info.setdefault("icao", src.get("icao"))
            info.setdefault("latitude", src.get("latitude"))
            info.setdefault("longitude", src.get("longitude"))
            info.setdefault("elevation_m", src.get("elevation_m"))
        rows.append(info)
    return pd.DataFrame(rows)


def merge_observations(files: Sequence[Path], logger: logging.Logger) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for path in files:
        try:
            sid_year = path.stem.split("_")
            station_id = sid_year[0]
            year = int(sid_year[1]) if len(sid_year) > 1 and sid_year[1].isdigit() else None
            parsed = parse_observation_file(path, station_id=station_id, year=year or -1, logger=logger)
            if parsed is not None and not parsed.empty:
                frames.append(parsed)
        except Exception as exc:
            logger.warning("Could not parse %s: %s", path, exc)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True, sort=False)
    if "timestamp_utc" in merged.columns:
        merged["timestamp_utc"] = pd.to_datetime(merged["timestamp_utc"], errors="coerce")
    merged = merged.sort_values([c for c in ["station_id", "timestamp_utc"] if c in merged.columns], kind="mergesort")
    return merged.reset_index(drop=True)


def download_and_build(cfg: DownloadConfig, logger: logging.Logger) -> Dict[str, Any]:
    cfg.ensure_dirs()
    session = build_session(cfg)

    history, inventory = load_history_inventory(cfg, session, logger)
    history_prepared = prepare_history_df(history)
    inventory_prepared = prepare_inventory_df(inventory)

    selected = filter_stations(history_prepared, inventory_prepared, cfg)
    selected_path = cfg.processed_root / "selected_stations.csv"
    selected.to_csv(selected_path, index=False)

    years = year_list(cfg)
    station_ids = selected["station_id"].dropna().astype(str).tolist() if "station_id" in selected.columns else []
    if cfg.max_stations and len(station_ids) > cfg.max_stations:
        station_ids = station_ids[: cfg.max_stations]

    download_results: List[Dict[str, Any]] = []
    downloaded_files: List[Path] = []
    failed: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    pairs = [(sid, year) for sid in station_ids for year in years]
    for sid, year in tqdm(pairs, desc="Downloading NOAA Global Hourly", unit="file"):
        ok, path, status = download_station_year(session, sid, year, cfg, logger)
        if ok:
            if path.exists():
                downloaded_files.append(path)
            if cfg.skip_existing and status is None:
                skipped.append({"station_id": sid, "year": year, "path": str(path), "reason": "existing"})
            else:
                download_results.append({"station_id": sid, "year": year, "path": str(path), "status": "downloaded"})
        else:
            failed.append({"station_id": sid, "year": year, "path": str(path), "status": status})

    merged = merge_observations(downloaded_files, logger)
    merged_output = write_table(merged, cfg.processed_root / "noaa_global_hourly_merged", cfg.output_format)

    stations = build_station_metadata(selected, history_prepared, inventory_prepared, years)
    stations_path = cfg.processed_root / "stations.csv"
    stations.to_csv(stations_path, index=False)

    manifest = {
        "created_at_utc": now_utc_iso(),
        "dataset": DATASET_NAME,
        "source_urls": {"history": HISTORY_URL, "inventory": INVENTORY_URL, "api_base": API_BASE_URL},
        "filters": {
            "station_ids": cfg.station_ids,
            "country_code": cfg.country_code,
            "min_year": cfg.min_year,
            "max_year": cfg.max_year,
            "bbox": list(cfg.bbox) if cfg.bbox is not None else None,
            "max_stations": cfg.max_stations,
        },
        "counts": {
            "history_rows": int(len(history_prepared)),
            "inventory_rows": int(len(inventory_prepared)),
            "selected_stations": int(len(selected)),
            "download_attempts": int(len(pairs)),
            "downloaded_files": int(len(downloaded_files)),
            "failed_downloads": int(len(failed)),
            "skipped_files": int(len(skipped)),
            "merged_rows": int(len(merged)),
        },
        "outputs": {
            "selected_stations_csv": str(selected_path),
            "merged_observations": str(merged_output),
            "stations_csv": str(stations_path),
        },
        "downloaded": download_results,
        "failed": failed,
        "skipped": skipped,
    }
    manifest_path = cfg.logs_dir / "noaa_download_manifest.json"
    safe_json_dump(manifest, manifest_path)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="download_noaa_global_hourly.py",
        description="Download NOAA NCEI Global Hourly / ISD station-level data.",
    )
    parser.add_argument("--station-ids", default="", help="Comma-separated NOAA station ids.")
    parser.add_argument("--country-code", default=None, help="Country code filter, e.g. KZ.")
    parser.add_argument("--min-year", type=int, default=None, help="Minimum year to download.")
    parser.add_argument("--max-year", type=int, default=None, help="Maximum year to download.")
    parser.add_argument("--bbox", default=None, help="Bounding box min_lon,min_lat,max_lon,max_lat.")
    parser.add_argument("--max-stations", type=int, default=20, help="Maximum number of stations to keep.")
    parser.add_argument("--out-dir", default="./data", help="Root output directory.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already downloaded files.")
    parser.add_argument("--format", choices=["parquet", "csv"], default="parquet", help="Merged output format.")
    parser.add_argument("--quiet", action="store_true", help="Reduce console logging.")
    return parser


def config_from_args(args: argparse.Namespace) -> DownloadConfig:
    return DownloadConfig(
        out_dir=Path(args.out_dir),
        station_ids=parse_station_ids(args.station_ids),
        country_code=args.country_code.strip().upper() if args.country_code else None,
        min_year=args.min_year,
        max_year=args.max_year,
        bbox=parse_bbox(args.bbox),
        max_stations=int(args.max_stations),
        skip_existing=bool(args.skip_existing),
        output_format=args.format,
        verbose=not bool(args.quiet),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    cfg.ensure_dirs()
    logger = setup_logging(cfg.logs_dir / "noaa_global_hourly_download.log", verbose=cfg.verbose)
    logger.info("Starting NOAA Global Hourly download")
    logger.info("Output root: %s", cfg.data_root.resolve())
    logger.info("Filters: station_ids=%s country=%s min_year=%s max_year=%s bbox=%s max_stations=%s skip_existing=%s format=%s",
                cfg.station_ids, cfg.country_code, cfg.min_year, cfg.max_year, cfg.bbox, cfg.max_stations, cfg.skip_existing, cfg.output_format)
    try:
        manifest = download_and_build(cfg, logger)
        logger.info("Completed. Selected stations: %s | Downloads attempted: %s | Failed: %s",
                    manifest["counts"]["selected_stations"],
                    manifest["counts"]["download_attempts"],
                    manifest["counts"]["failed_downloads"])
        logger.info("Manifest saved to %s", cfg.logs_dir / "noaa_download_manifest.json")
        return 0
    except Exception as exc:
        logger.exception("Fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
