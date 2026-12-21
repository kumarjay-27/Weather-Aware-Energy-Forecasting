"""Prepare validated weather data for FrostGrid simulation."""

import hashlib
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from data.download_weather import (
    METADATA_FILE,
    MULTILOCATION_METADATA_FILE,
    OUTPUT_FILE,
    get_location_metadata_path,
    get_location_raw_path,
    validate_weather,
)
from data.locations import LOCATION_REGISTRY, get_location
from ml.config import (
    COOLING_BALANCE_TEMP_C,
    HEATING_BALANCE_TEMP_C,
    METADATA_DIR,
    PROCESSED_DATA_DIR,
    TIMEZONE,
)

PROCESSED_FILE = (
    PROCESSED_DATA_DIR / "jaipur_weather_features.csv"
)

PROCESSED_METADATA_FILE = (
    METADATA_DIR / "processed_weather_metadata.json"
)

MULTILOCATION_PROCESSED_FILE = (
    PROCESSED_DATA_DIR / "multilocation_weather_features.csv"
)

MULTILOCATION_PROCESSED_METADATA_FILE = (
    METADATA_DIR / "processed_multilocation_weather_metadata.json"
)

REQUIRED_COLUMNS = [
    "timestamp",
    "temperature_c",
    "humidity_pct",
]


def verify_source_integrity() -> dict:
    """Verify that the raw dataset matches its metadata."""

    if not OUTPUT_FILE.exists():
        raise FileNotFoundError(
            "Raw weather dataset missing. "
            "Run python -m data.download_weather first."
        )

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            "Weather provenance metadata is missing."
        )

    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )

    actual_checksum = hashlib.sha256(
        OUTPUT_FILE.read_bytes()
    ).hexdigest()

    if actual_checksum != metadata["sha256"]:
        raise ValueError("Raw dataset checksum mismatch")

    print("Raw dataset integrity verified")

    return metadata


def load_weather() -> pd.DataFrame:
    """Load and revalidate the historical weather dataset."""

    df = pd.read_csv(OUTPUT_FILE)

    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError("Unexpected weather dataset columns")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise",
        utc=True,
    ).dt.tz_convert(TIMEZONE)

    for column in ["temperature_c", "humidity_pct"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    validate_weather(df)

    return df


def add_temporal_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract calendar-based features."""

    df = df.copy()

    timestamps = df["timestamp"].dt

    df["hour"] = timestamps.hour
    df["day_of_week"] = timestamps.day_of_week
    df["month"] = timestamps.month
    df["day_of_year"] = timestamps.day_of_year

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    season_conditions = [
        df["month"].isin([12, 1, 2]),
        df["month"].isin([3, 4, 5, 6]),
        df["month"].isin([7, 8, 9]),
        df["month"].isin([10, 11]),
    ]

    season_labels = [
        "winter",
        "summer",
        "monsoon",
        "autumn",
    ]

    df["season"] = np.select(
        season_conditions,
        season_labels,
        default="unknown",
    )

    return df


def add_weather_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate heating and cooling degree features."""

    df = df.copy()

    df["heating_degree"] = (
        HEATING_BALANCE_TEMP_C - df["temperature_c"]
    ).clip(lower=0)

    df["cooling_degree"] = (
        df["temperature_c"] - COOLING_BALANCE_TEMP_C
    ).clip(lower=0)

    return df


def add_cyclical_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Encode periodic calendar features."""

    df = df.copy()

    cyclical_columns = [
        ("hour", "hour", 24, 0),
        ("day_of_week", "weekday", 7, 0),
        ("month", "month", 12, 1),
    ]

    for column, prefix, period, offset in cyclical_columns:
        angle = (
            2 * np.pi * (df[column] - offset) / period
        )

        df[f"{prefix}_sin"] = np.sin(angle)
        df[f"{prefix}_cos"] = np.cos(angle)

    return df


def validate_processed_data(
    df: pd.DataFrame,
    expected_records: int,
) -> None:
    """Validate all generated features."""

    if len(df) != expected_records:
        raise ValueError(
            "Record count changed during preprocessing"
        )

    if df.isna().any().any():
        raise ValueError("Missing processed feature values")

    if "location_id" in df.columns:
        if df.duplicated(subset=["location_id", "timestamp"]).any():
            raise ValueError("Duplicate (location_id, timestamp) pairs detected")
    elif df["timestamp"].duplicated().any():
        raise ValueError("Duplicate processed timestamps")

    numeric = df.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Non-finite processed feature values")

    if not df["hour"].between(0, 23).all():
        raise ValueError("Invalid hour feature")

    if not df["day_of_week"].between(0, 6).all():
        raise ValueError("Invalid weekday feature")

    if not df["month"].between(1, 12).all():
        raise ValueError("Invalid month feature")

    if not df["is_weekend"].isin([0, 1]).all():
        raise ValueError("Invalid weekend feature")

    if (df["season"] == "unknown").any():
        raise ValueError("Unknown season detected")

    if (df["heating_degree"] < 0).any():
        raise ValueError("Negative heating degree")

    if (df["cooling_degree"] < 0).any():
        raise ValueError("Negative cooling degree")

    if (
        (df["heating_degree"] > 0)
        & (df["cooling_degree"] > 0)
    ).any():
        raise ValueError(
            "Simultaneous heating and cooling degree values"
        )

    for prefix in ["hour", "weekday", "month"]:
        magnitude = (
            df[f"{prefix}_sin"] ** 2
            + df[f"{prefix}_cos"] ** 2
        )

        if not np.allclose(magnitude, 1.0):
            raise ValueError(
                f"Invalid cyclical encoding: {prefix}"
            )

    print("Processed dataset validation passed")


def save_processed_data(
    df: pd.DataFrame,
    source_metadata: dict,
) -> None:
    """Save processed data and its provenance metadata."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(PROCESSED_FILE, index=False)

    checksum = hashlib.sha256(
        PROCESSED_FILE.read_bytes()
    ).hexdigest()

    metadata = {
        "dataset_name": "FrostGrid Processed Weather",
        "data_type": "weather_features",
        "source_dataset": source_metadata["dataset_name"],
        "source_sha256": source_metadata["sha256"],
        "processed_sha256": checksum,
        "records": len(df),
        "feature_count": len(df.columns),
        "columns": list(df.columns),
        "timezone": TIMEZONE,
        "heating_balance_temp_c": HEATING_BALANCE_TEMP_C,
        "cooling_balance_temp_c": COOLING_BALANCE_TEMP_C,
        "processed_at_utc": datetime.now(
            UTC
        ).isoformat(),
        "validation_status": "passed",
        "energy_measurements_included": False,
        "season_mapping": {
            "winter": [12, 1, 2],
            "summer": [3, 4, 5, 6],
            "monsoon": [7, 8, 9],
            "autumn": [10, 11],
        },
    }

    PROCESSED_METADATA_FILE.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print(f"Processed dataset saved: {PROCESSED_FILE}")
    print(f"Metadata saved: {PROCESSED_METADATA_FILE}")


def print_summary(df: pd.DataFrame) -> None:
    """Display processed dataset statistics."""

    print("\n" + "=" * 55)
    print("FROSTGRID PREPROCESSED WEATHER SUMMARY")
    print("=" * 55)

    print(f"Records: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Missing values: {df.isna().sum().sum()}")

    print("\nSeason distribution:")
    print(df["season"].value_counts())

    print("\nTemperature-driven feature statistics:")
    print(
        df[["heating_degree", "cooling_degree"]]
        .describe()
        .round(3)
    )

    print("\nFirst five records:")
    print(
        df[
            [
                "timestamp",
                "temperature_c",
                "season",
                "heating_degree",
                "cooling_degree",
            ]
        ].head().to_string(index=False)
    )

    print("=" * 55)


def prepare_multilocation_weather(
    location_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Preprocess and validate all acquired regional weather datasets."""
    specs = (
        [get_location(loc_id) for loc_id in location_ids]
        if location_ids
        else list(LOCATION_REGISTRY.values())
    )

    frames: list[pd.DataFrame] = []
    per_location_meta: dict[str, dict] = {}
    expected_total = 0

    for spec in specs:
        raw_path = get_location_raw_path(spec)
        meta_path = get_location_metadata_path(spec)
        if not (raw_path.exists() and meta_path.exists()):
            raise FileNotFoundError(
                f"Missing raw weather or metadata for {spec.location_id}. "
                "Run python -m data.download_weather first."
            )

        src_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        if actual_sha != src_meta["sha256"]:
            raise ValueError(f"Raw dataset checksum mismatch for {spec.location_id}")

        loc_df = pd.read_csv(raw_path)
        if list(loc_df.columns) != REQUIRED_COLUMNS:
            raise ValueError(f"Unexpected weather columns for {spec.location_id}")

        loc_df["timestamp"] = pd.to_datetime(
            loc_df["timestamp"], errors="raise", utc=True
        ).dt.tz_convert(TIMEZONE)
        for col in ["temperature_c", "humidity_pct"]:
            loc_df[col] = pd.to_numeric(loc_df[col], errors="raise")

        validate_weather(loc_df)
        loc_df = add_temporal_features(loc_df)
        loc_df = add_weather_features(loc_df)
        loc_df = add_cyclical_features(loc_df)

        ret_coords = src_meta.get("returned_coordinates", {})
        loc_df["location_id"] = spec.location_id
        loc_df["climate_zone"] = spec.climate_zone
        loc_df["latitude"] = float(ret_coords.get("latitude") or spec.latitude)
        loc_df["longitude"] = float(ret_coords.get("longitude") or spec.longitude)
        loc_df["elevation_m"] = float(
            src_meta.get("elevation_m")
            if src_meta.get("elevation_m") is not None
            else spec.default_elevation_m
        )

        expected_total += int(src_meta["records"])
        per_location_meta[spec.location_id] = {
            "source_sha256": src_meta["sha256"],
            "records": len(loc_df),
            "temp_min_c": round(float(loc_df["temperature_c"].min()), 2),
            "temp_mean_c": round(float(loc_df["temperature_c"].mean()), 2),
            "temp_max_c": round(float(loc_df["temperature_c"].max()), 2),
            "humidity_mean_pct": round(float(loc_df["humidity_pct"].mean()), 2),
            "elevation_m": float(loc_df["elevation_m"].iloc[0]),
        }
        frames.append(loc_df)

    combined = pd.concat(frames, ignore_index=True)
    validate_processed_data(combined, expected_records=expected_total)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(MULTILOCATION_PROCESSED_FILE, index=False)
    combined_sha = hashlib.sha256(
        MULTILOCATION_PROCESSED_FILE.read_bytes()
    ).hexdigest()

    metadata = {
        "dataset_name": "FrostGrid Multi-Location Processed Weather 2023-2025",
        "data_type": "multilocation_weather_features",
        "locations": list(per_location_meta.keys()),
        "location_count": len(per_location_meta),
        "records": len(combined),
        "feature_count": len(combined.columns),
        "columns": list(combined.columns),
        "processed_sha256": combined_sha,
        "timezone": TIMEZONE,
        "heating_balance_temp_c": HEATING_BALANCE_TEMP_C,
        "cooling_balance_temp_c": COOLING_BALANCE_TEMP_C,
        "per_location": per_location_meta,
        "processed_at_utc": datetime.now(UTC).isoformat(),
        "validation_status": "passed",
        "energy_measurements_included": False,
    }
    MULTILOCATION_PROCESSED_METADATA_FILE.write_text(
        json.dumps(metadata, indent=4), encoding="utf-8"
    )
    print(f"Multi-location processed dataset saved: {MULTILOCATION_PROCESSED_FILE}")
    print(f"Multi-location metadata saved: {MULTILOCATION_PROCESSED_METADATA_FILE}")
    return combined, metadata


def main() -> None:
    """Execute the weather preprocessing pipeline."""

    source_metadata = verify_source_integrity()

    df = load_weather()

    df = add_temporal_features(df)
    df = add_weather_features(df)
    df = add_cyclical_features(df)

    validate_processed_data(
        df,
        expected_records=source_metadata["records"],
    )

    save_processed_data(df, source_metadata)
    print_summary(df)

    if MULTILOCATION_METADATA_FILE.exists():
        manifest = json.loads(MULTILOCATION_METADATA_FILE.read_text(encoding="utf-8"))
        acquired = manifest.get("acquired_locations", [])
        if len(acquired) > 1:
            prepare_multilocation_weather(location_ids=acquired)


if __name__ == "__main__":
    main()
