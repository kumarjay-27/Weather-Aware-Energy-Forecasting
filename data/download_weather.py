"""Download and validate historical weather data across FrostGrid locations."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from data.locations import LOCATION_REGISTRY, LocationSpec, get_location
from ml.config import METADATA_DIR, RAW_DATA_DIR, TIMEZONE

# Historical weather source
API_URL = "https://archive-api.open-meteo.com/v1/archive"

# Backward-compatible Jaipur defaults
LOCATION = "Jaipur, Rajasthan, India"
LATITUDE = 26.9124
LONGITUDE = 75.7873

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

OUTPUT_FILE = RAW_DATA_DIR / "jaipur_weather_2023_2025.csv"
METADATA_FILE = METADATA_DIR / "weather_metadata.json"
MULTILOCATION_METADATA_FILE = METADATA_DIR / "multilocation_weather_metadata.json"

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
]


def create_session() -> requests.Session:
    """Create an HTTP session with retry and rate-limit (429) handling."""
    retry = Retry(
        total=5,
        connect=3,
        read=3,
        backoff_factor=2.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )

    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def get_location_raw_path(spec: LocationSpec) -> Path:
    """Return raw CSV path for a location."""
    return RAW_DATA_DIR / spec.raw_csv_name


def get_location_metadata_path(spec: LocationSpec) -> Path:
    """Return per-location metadata JSON path, preserving Jaipur's existing file."""
    if spec.location_id == "jaipur":
        return METADATA_FILE
    return METADATA_DIR / f"weather_metadata_{spec.location_id}.json"


def download_weather(
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    location_label: str = LOCATION,
) -> dict[str, Any]:
    """Retrieve hourly historical weather data from Open-Meteo."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(WEATHER_VARIABLES),
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
    }

    print(f"Downloading historical weather for {location_label}")
    print(f"Period: {START_DATE} to {END_DATE}")

    with create_session() as session:
        response = session.get(
            API_URL,
            params=params,
            timeout=(15, 120),
        )
        response.raise_for_status()
        payload = response.json()

    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Weather API error"))

    if "hourly" not in payload:
        raise ValueError("Hourly weather data missing from API response")

    return payload


def prepare_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert the API response into a standard hourly dataset."""
    if payload.get("timezone") != TIMEZONE:
        raise ValueError("Unexpected timezone in API response")

    units = payload.get("hourly_units", {})
    if units.get("temperature_2m") != "°C":
        raise ValueError("Unexpected temperature unit")
    if units.get("relative_humidity_2m") != "%":
        raise ValueError("Unexpected humidity unit")

    hourly = payload["hourly"]
    df = pd.DataFrame(
        {
            "timestamp": hourly["time"],
            "temperature_c": hourly["temperature_2m"],
            "humidity_pct": hourly["relative_humidity_2m"],
        }
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise",
    ).dt.tz_localize(TIMEZONE)

    for column in ["temperature_c", "humidity_pct"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    return df


def validate_weather(df: pd.DataFrame) -> None:
    """Reject incomplete or invalid historical weather data."""
    if df.empty:
        raise ValueError("Weather dataset is empty")

    if df.isna().any().any():
        raise ValueError(f"Missing values detected:\n{df.isna().sum()}")

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected")

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("Timestamps are not chronologically ordered")

    expected_timestamps = pd.date_range(
        start=START_DATE,
        end=f"{END_DATE} 23:00:00",
        freq="h",
        tz=TIMEZONE,
    )
    actual_timestamps = pd.DatetimeIndex(df["timestamp"])
    if not actual_timestamps.equals(expected_timestamps):
        raise ValueError("Missing or unexpected hourly timestamps")

    numeric_values = df[["temperature_c", "humidity_pct"]].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Non-finite weather values detected")

    if not df["temperature_c"].between(-60, 65).all():
        raise ValueError("Temperature outside accepted bounds")

    if not df["humidity_pct"].between(0, 100).all():
        raise ValueError("Invalid relative humidity values")


def _build_metadata(
    df: pd.DataFrame,
    payload: dict[str, Any],
    spec: LocationSpec,
    checksum: str,
) -> dict[str, Any]:
    return {
        "dataset_name": f"{spec.display_name} Historical Weather 2023-2025",
        "location_id": spec.location_id,
        "climate_zone": spec.climate_zone,
        "default_facility_id": spec.default_facility_id,
        "source": "Open-Meteo Historical Weather API",
        "source_url": API_URL,
        "documentation_url": (
            "https://open-meteo.com/en/docs/historical-weather-api"
        ),
        "data_type": "historical_weather",
        "energy_measurements_included": False,
        "location": spec.display_name,
        "requested_coordinates": {
            "latitude": spec.latitude,
            "longitude": spec.longitude,
        },
        "returned_coordinates": {
            "latitude": payload.get("latitude"),
            "longitude": payload.get("longitude"),
        },
        "elevation_m": payload.get("elevation"),
        "timezone": TIMEZONE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "frequency": "hourly",
        "records": len(df),
        "columns": list(df.columns),
        "units": {
            "temperature_c": "Celsius",
            "humidity_pct": "Percent",
        },
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "sha256": checksum,
        "validation_status": "passed",
        "attribution": "Weather data by Open-Meteo",
        "license": "CC BY 4.0 (non-commercial free API tier)",
        "license_review_status": "pending",
    }


def save_weather(
    df: pd.DataFrame,
    payload: dict[str, Any],
    output_file: Path = OUTPUT_FILE,
    metadata_file: Path = METADATA_FILE,
    spec: LocationSpec | None = None,
) -> dict[str, Any]:
    """Save the dataset and reproducibility metadata for one location."""
    loc_spec = spec or get_location("jaipur")
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_file, index=False)
    checksum = hashlib.sha256(output_file.read_bytes()).hexdigest()
    metadata = _build_metadata(df, payload, loc_spec, checksum)

    metadata_file.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )
    print(f"Dataset saved: {output_file}")
    print(f"Metadata saved: {metadata_file}")
    return metadata


def _load_valid_cached_location(spec: LocationSpec) -> dict[str, Any] | None:
    """Return existing metadata if cached CSV & checksum are intact and valid."""
    csv_path = get_location_raw_path(spec)
    meta_path = get_location_metadata_path(spec)
    if not (csv_path.exists() and meta_path.exists()):
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        if actual_sha != meta.get("sha256"):
            return None

        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="raise", utc=True
        ).dt.tz_convert(TIMEZONE)
        df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="raise")
        df["humidity_pct"] = pd.to_numeric(df["humidity_pct"], errors="raise")
        validate_weather(df)

        # Backfill location_id in returned manifest entry if older Jaipur metadata lacks it
        enriched = dict(meta)
        enriched.setdefault("location_id", spec.location_id)
        enriched.setdefault("climate_zone", spec.climate_zone)
        enriched.setdefault("default_facility_id", spec.default_facility_id)
        enriched["raw_file"] = f"data/raw/{csv_path.name}"
        enriched["metadata_file"] = f"data/metadata/{meta_path.name}"
        enriched["cache_reused"] = True
        return enriched
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def acquire_locations(
    location_ids: list[str] | None = None,
    force: bool = False,
    rate_limit_delay_sec: float = 1.5,
) -> dict[str, Any]:
    """Acquire, cache, and validate weather data across multiple locations."""
    selected = (
        [get_location(loc_id) for loc_id in location_ids]
        if location_ids
        else list(LOCATION_REGISTRY.values())
    )

    locations_summary: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for idx, spec in enumerate(selected):
        if not force:
            cached = _load_valid_cached_location(spec)
            if cached is not None:
                print(f"[CACHE REUSED] {spec.location_id} ({spec.display_name})")
                locations_summary[spec.location_id] = cached
                continue

        try:
            if idx > 0 and rate_limit_delay_sec > 0:
                time.sleep(rate_limit_delay_sec)
            payload = download_weather(
                latitude=spec.latitude,
                longitude=spec.longitude,
                location_label=spec.display_name,
            )
            df = prepare_dataframe(payload)
            validate_weather(df)
            csv_path = get_location_raw_path(spec)
            meta_path = get_location_metadata_path(spec)
            meta = save_weather(
                df=df,
                payload=payload,
                output_file=csv_path,
                metadata_file=meta_path,
                spec=spec,
            )
            meta["raw_file"] = f"data/raw/{csv_path.name}"
            meta["metadata_file"] = f"data/metadata/{meta_path.name}"
            meta["cache_reused"] = False
            locations_summary[spec.location_id] = meta
        except (requests.RequestException, RuntimeError, ValueError, KeyError, OSError) as exc:
            errors[spec.location_id] = str(exc)
            print(f"[ERROR] Failed to acquire {spec.location_id}: {exc}")

    manifest = {
        "dataset_name": "FrostGrid Multi-Location Historical Weather 2023-2025",
        "source": "Open-Meteo Historical Weather API",
        "period": {"start_date": START_DATE, "end_date": END_DATE},
        "timezone": TIMEZONE,
        "requested_locations": [spec.location_id for spec in selected],
        "acquired_locations": list(locations_summary.keys()),
        "failed_locations": errors,
        "total_records": sum(int(m["records"]) for m in locations_summary.values()),
        "locations": locations_summary,
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    MULTILOCATION_METADATA_FILE.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    if errors:
        raise RuntimeError(
            f"Weather acquisition failed for {list(errors.keys())}; "
            f"successfully acquired data preserved in {MULTILOCATION_METADATA_FILE}."
        )
    return manifest


def print_summary(df: pd.DataFrame) -> None:
    """Display a concise dataset quality report."""
    print("\n" + "=" * 55)
    print("FROSTGRID WEATHER DATASET SUMMARY")
    print("=" * 55)
    print(f"Total records: {len(df):,}")
    print(f"Start: {df['timestamp'].min()}")
    print(f"End: {df['timestamp'].max()}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Duplicates: {df['timestamp'].duplicated().sum()}")
    print("=" * 55)


def main() -> None:
    """Execute multi-location historical weather acquisition."""
    parser = argparse.ArgumentParser(
        description="Download and validate FrostGrid multi-location weather data."
    )
    parser.add_argument(
        "--locations",
        nargs="+",
        default=None,
        help="Optional subset of location_ids to download.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even when valid cached files exist.",
    )
    args = parser.parse_args()

    manifest = acquire_locations(location_ids=args.locations, force=args.force)
    print(
        f"\nAcquisition complete: {len(manifest['acquired_locations'])} locations, "
        f"{manifest['total_records']:,} total records."
    )


if __name__ == "__main__":
    main()
