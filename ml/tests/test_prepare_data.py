"""Automated tests for weather data acquisition validation and preprocessing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.prepare_data import (
    PROCESSED_FILE,
    PROCESSED_METADATA_FILE,
    add_cyclical_features,
    add_temporal_features,
    add_weather_features,
    load_weather,
    validate_processed_data,
    verify_source_integrity,
)
from ml.config import (
    COOLING_BALANCE_TEMP_C,
    HEATING_BALANCE_TEMP_C,
    TIMEZONE,
)


def _sample_weather_df() -> pd.DataFrame:
    """Create a small valid weather dataframe spanning multiple seasons."""
    timestamps = pd.to_datetime(
        [
            "2024-01-06 00:00:00",  # Saturday (weekend), winter
            "2024-04-15 14:00:00",  # Monday (weekday), summer
            "2024-08-10 18:00:00",  # Saturday (weekend), monsoon
            "2024-10-21 23:00:00",  # Monday (weekday), autumn
        ]
    ).tz_localize(TIMEZONE)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_c": [10.0, 38.0, 21.0, 18.0],
            "humidity_pct": [75.0, 20.0, 82.0, 50.0],
        }
    )


def test_raw_and_processed_checksums_and_record_count() -> None:
    """Verify raw and processed files exist, checksums match metadata, and record count is preserved."""
    source_meta = verify_source_integrity()
    assert source_meta["records"] == 26304

    assert PROCESSED_FILE.exists()
    assert PROCESSED_METADATA_FILE.exists()

    processed_meta = json.loads(
        PROCESSED_METADATA_FILE.read_text(encoding="utf-8")
    )
    actual_processed_sha = hashlib.sha256(
        PROCESSED_FILE.read_bytes()
    ).hexdigest()

    assert actual_processed_sha == processed_meta["processed_sha256"]
    assert processed_meta["source_sha256"] == source_meta["sha256"]
    assert processed_meta["records"] == source_meta["records"] == 26304

    raw_df = load_weather()
    processed_df = pd.read_csv(PROCESSED_FILE)
    assert len(raw_df) == len(processed_df) == 26304
    assert processed_df.shape == (26304, 17)


def test_temporal_features() -> None:
    """Verify calendar, weekend, and season feature extraction."""
    df = add_temporal_features(_sample_weather_df())

    assert list(df["hour"]) == [0, 14, 18, 23]
    assert list(df["day_of_week"]) == [5, 0, 5, 0]
    assert list(df["month"]) == [1, 4, 8, 10]
    assert list(df["is_weekend"]) == [1, 0, 1, 0]
    assert list(df["season"]) == ["winter", "summer", "monsoon", "autumn"]
    assert list(df["day_of_year"]) == [6, 106, 223, 295]


def test_temperature_driven_features() -> None:
    """Verify heating and cooling degree calculations around balance temperatures."""
    df = add_weather_features(_sample_weather_df())

    expected_hd = [
        max(0.0, HEATING_BALANCE_TEMP_C - 10.0),
        0.0,
        0.0,
        0.0,
    ]
    expected_cd = [
        0.0,
        max(0.0, 38.0 - COOLING_BALANCE_TEMP_C),
        0.0,
        0.0,
    ]

    assert np.allclose(df["heating_degree"], expected_hd)
    assert np.allclose(df["cooling_degree"], expected_cd)
    assert not ((df["heating_degree"] > 0) & (df["cooling_degree"] > 0)).any()


def test_cyclical_encoding() -> None:
    """Verify cyclical sine/cosine pairs lie on the unit circle and capture periodicity."""
    df = add_temporal_features(_sample_weather_df())
    df = add_cyclical_features(df)

    for prefix in ["hour", "weekday", "month"]:
        mag = df[f"{prefix}_sin"] ** 2 + df[f"{prefix}_cos"] ** 2
        assert np.allclose(mag, 1.0)

    # Hour 0 -> sin=0, cos=1
    assert np.isclose(df.loc[0, "hour_sin"], 0.0)
    assert np.isclose(df.loc[0, "hour_cos"], 1.0)
    # Month 1 (offset 1) -> sin=0, cos=1
    assert np.isclose(df.loc[0, "month_sin"], 0.0)
    assert np.isclose(df.loc[0, "month_cos"], 1.0)


def test_validate_processed_data_rejects_invalid_inputs() -> None:
    """Verify invalid processed dataframes raise ValueError."""
    base = add_cyclical_features(
        add_weather_features(add_temporal_features(_sample_weather_df()))
    )
    validate_processed_data(base, expected_records=4)

    with pytest.raises(ValueError, match="Record count"):
        validate_processed_data(base, expected_records=5)

    missing_df = base.copy()
    missing_df.loc[0, "temperature_c"] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        validate_processed_data(missing_df, expected_records=4)

    dup_df = base.copy()
    dup_df.loc[1, "timestamp"] = dup_df.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_processed_data(dup_df, expected_records=4)

    inf_df = base.copy()
    inf_df.loc[0, "heating_degree"] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        validate_processed_data(inf_df, expected_records=4)

    bad_hour = base.copy()
    bad_hour.loc[0, "hour"] = 24
    with pytest.raises(ValueError, match="Invalid hour"):
        validate_processed_data(bad_hour, expected_records=4)

    simultaneous = base.copy()
    simultaneous.loc[0, "heating_degree"] = 2.0
    simultaneous.loc[0, "cooling_degree"] = 2.0
    with pytest.raises(ValueError, match="Simultaneous"):
        validate_processed_data(simultaneous, expected_records=4)

    bad_cyc = base.copy()
    bad_cyc.loc[0, "hour_sin"] = 0.0
    bad_cyc.loc[0, "hour_cos"] = 0.0
    with pytest.raises(ValueError, match="Invalid cyclical"):
        validate_processed_data(bad_cyc, expected_records=4)


def test_verify_source_integrity_detects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify checksum mismatch and missing file checks."""
    from data import prepare_data

    raw_file = tmp_path / "raw.csv"
    meta_file = tmp_path / "meta.json"
    raw_file.write_text("timestamp,temperature_c,humidity_pct\n", encoding="utf-8")
    meta_file.write_text(json.dumps({"sha256": "deadbeef"}), encoding="utf-8")

    monkeypatch.setattr(prepare_data, "OUTPUT_FILE", raw_file)
    monkeypatch.setattr(prepare_data, "METADATA_FILE", meta_file)

    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_source_integrity()

    raw_file.unlink()
    with pytest.raises(FileNotFoundError):
        verify_source_integrity()
