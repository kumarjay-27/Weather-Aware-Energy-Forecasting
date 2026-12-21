"""Automated tests for FrostGrid multi-region data, simulation, features, and API."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.locations import LOCATION_REGISTRY, resolve_facility_location
from data.prepare_data import (
    MULTILOCATION_PROCESSED_FILE,
    MULTILOCATION_PROCESSED_METADATA_FILE,
    validate_processed_data,
)
from ml.config import (
    HISTORY_HOURS,
    HORIZON_HOURS,
    SCHEMA_VERSION,
    TIMEZONE,
)
from ml.evaluate import MULTIREGION_EVALUATION_REPORT_PATH
from ml.features import (
    MULTIREGION_FEATURE_COLUMNS,
    build_multiregion_training_features,
)
from ml.predict import generate_forecast
from ml.schemas import ForecastSource
from ml.train import (
    MODEL_ARTIFACT_PATH,
    MULTIREGION_MODEL_ARTIFACT_PATH,
    MULTIREGION_MODEL_METADATA_PATH,
)
from ml.uncertainty import (
    CALIBRATION_ARTIFACT_PATH,
    MULTIREGION_CALIBRATION_ARTIFACT_PATH,
    load_uncertainty_calibration,
    resolve_calibration_margin,
)
from simulation.config import (
    MULTILOCATION_SIMULATION_FILE,
    MULTILOCATION_SIMULATION_METADATA_FILE,
)
from simulation.generator import validate_simulated_demand
from simulation.hostel import simulate_multiregion_hostel_demand


def test_multilocation_processed_weather_and_uniqueness_rules() -> None:
    """Verify 6-city processed weather dataset and (location_id, timestamp) uniqueness."""
    assert len(LOCATION_REGISTRY) == 6
    assert MULTILOCATION_PROCESSED_FILE.exists()
    assert MULTILOCATION_PROCESSED_METADATA_FILE.exists()

    meta = json.loads(
        MULTILOCATION_PROCESSED_METADATA_FILE.read_text(encoding="utf-8")
    )
    actual_sha = hashlib.sha256(
        MULTILOCATION_PROCESSED_FILE.read_bytes()
    ).hexdigest()
    assert actual_sha == meta["processed_sha256"]
    assert meta["location_count"] == 6
    assert meta["records"] == 157824

    # Identical timestamps across two different cities must be accepted
    sample_ts = pd.date_range("2025-01-01", periods=4, freq="h", tz=TIMEZONE)
    df_two = pd.read_csv(MULTILOCATION_PROCESSED_FILE, nrows=4)
    df_two["timestamp"] = sample_ts
    df_b = df_two.copy()
    df_b["location_id"] = "new_delhi"
    combined = pd.concat([df_two, df_b], ignore_index=True)
    validate_processed_data(combined, expected_records=8)

    # Duplicate (location_id, timestamp) must be rejected
    dup = pd.concat([df_two, df_two], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_processed_data(dup, expected_records=8)


def test_multiregion_simulation_integrity_and_isolation() -> None:
    """Verify 157,824-row multi-region simulation invariants and deterministic seeds."""
    assert MULTILOCATION_SIMULATION_FILE.exists()
    assert MULTILOCATION_SIMULATION_METADATA_FILE.exists()

    meta = json.loads(
        MULTILOCATION_SIMULATION_METADATA_FILE.read_text(encoding="utf-8")
    )
    actual_sha = hashlib.sha256(
        MULTILOCATION_SIMULATION_FILE.read_bytes()
    ).hexdigest()
    assert actual_sha == meta["dataset_sha256"]
    assert meta["is_synthetic"] is True
    assert meta["records"] == 157824

    # Small two-city reproducibility and independence check
    wx_jaipur = pd.read_csv(MULTILOCATION_PROCESSED_FILE, nrows=72)
    wx_jaipur["timestamp"] = pd.to_datetime(wx_jaipur["timestamp"], utc=True).dt.tz_convert(
        TIMEZONE
    )
    wx_shimla = wx_jaipur.copy()
    wx_shimla["location_id"] = "shimla"
    wx_shimla["temperature_c"] = wx_shimla["temperature_c"] - 10.0
    wx_shimla["heating_degree"] = np.maximum(0.0, 18.0 - wx_shimla["temperature_c"])
    wx_shimla["cooling_degree"] = np.maximum(0.0, wx_shimla["temperature_c"] - 24.0)

    sim_two = simulate_multiregion_hostel_demand(
        pd.concat([wx_jaipur, wx_shimla], ignore_index=True)
    )
    validate_simulated_demand(sim_two, expected_records=144)
    assert set(sim_two["facility_id"].unique()) == {"hostel-01", "hostel-shimla-01"}


def test_grouped_lags_prevent_cross_location_leakage() -> None:
    """Perturbing city A's demand must never alter city B's lag or rolling features."""
    ts = pd.date_range("2025-01-01", periods=200, freq="h", tz=TIMEZONE)
    city_a = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_c": 15.0,
            "humidity_pct": 60.0,
            "location_id": "jaipur",
            "latitude": 26.9124,
            "longitude": 75.7873,
            "elevation_m": 431.0,
            "actual_baseline_kw": np.linspace(15.0, 35.0, 200),
        }
    )
    city_b = city_a.copy()
    city_b["location_id"] = "shimla"
    city_b["latitude"] = 31.1048
    city_b["elevation_m"] = 2195.0
    city_b["actual_baseline_kw"] = np.linspace(40.0, 55.0, 200)

    x_orig, _, _, grp_orig = build_multiregion_training_features(
        pd.concat([city_a, city_b], ignore_index=True)
    )
    assert list(x_orig.columns) == list(MULTIREGION_FEATURE_COLUMNS)
    # 200 - 168 = 32 rows per city -> 64 total
    assert len(x_orig) == 64

    # Corrupt all of city_a's target values
    city_a_corrupt = city_a.copy()
    city_a_corrupt["actual_baseline_kw"] = 999.0
    x_pert, _, _, grp_pert = build_multiregion_training_features(
        pd.concat([city_a_corrupt, city_b], ignore_index=True)
    )

    b_mask_orig = grp_orig == "shimla"
    b_mask_pert = grp_pert == "shimla"
    pd.testing.assert_frame_equal(
        x_orig.loc[b_mask_orig].reset_index(drop=True),
        x_pert.loc[b_mask_pert].reset_index(drop=True),
    )


def test_multiregion_artifacts_and_unseen_city_evaluation() -> None:
    """Verify 6-city model, regional calibration, and unseen-city evaluation artifacts."""
    assert MULTIREGION_MODEL_ARTIFACT_PATH.exists()
    assert MULTIREGION_MODEL_METADATA_PATH.exists()
    assert MULTIREGION_CALIBRATION_ARTIFACT_PATH.exists()
    assert MULTIREGION_EVALUATION_REPORT_PATH.exists()

    calib = load_uncertainty_calibration(MULTIREGION_CALIBRATION_ARTIFACT_PATH)
    for loc_id in LOCATION_REGISTRY:
        margin, scope = resolve_calibration_margin(calib, "ml", location_id=loc_id)
        assert scope == "regional"
        assert margin > 0.0

    fb_margin, fb_scope = resolve_calibration_margin(
        calib, "ml", location_id="unseen-city"
    )
    assert fb_scope == "global_fallback"
    assert fb_margin == calib["conservative_fallback_margins_kw"]["ml"]

    report = json.loads(
        MULTIREGION_EVALUATION_REPORT_PATH.read_text(encoding="utf-8")
    )
    assert len(report["per_city"]) == 6
    assert report["unseen_location_evaluation"]["held_out_city"] == "shimla"
    assert (
        report["unseen_location_evaluation"]["loco_rf"]["mae_kw"]
        < report["unseen_location_evaluation"]["seasonal_naive"]["mae_kw"]
    )


def test_multiregion_api_facility_resolution_and_backward_compat(
    tmp_path: Path,
) -> None:
    """Verify multi-region inference, unknown facility fallback, and Jaipur compatibility."""
    obs_ts = pd.date_range("2025-01-08 00:00:00", periods=HISTORY_HOURS, freq="h", tz=TIMEZONE)
    wx_ts = pd.date_range("2025-01-15 00:00:00", periods=HORIZON_HOURS, freq="h", tz=TIMEZONE)

    base_request = {
        "schema_version": SCHEMA_VERSION,
        "facility_id": "hostel-01",
        "forecast_start": wx_ts[0].isoformat(),
        "timezone": "Asia/Kolkata",
        "slot_minutes": 60,
        "horizon_hours": HORIZON_HOURS,
        "capacity_kw": 60.0,
        "recent_observations": [
            {"timestamp": ts.isoformat(), "actual_baseline_kw": 22.0}
            for ts in obs_ts
        ],
        "future_weather": [
            {"timestamp": ts.isoformat(), "temperature_c": 10.0, "humidity_pct": 65.0}
            for ts in wx_ts
        ],
    }

    # 1. Existing Jaipur facility (hostel-01) uses Jaipur regional margin
    jaipur_resp = generate_forecast(base_request)
    assert jaipur_resp.forecast_source == ForecastSource.ML
    assert resolve_facility_location("hostel-01").location_id == "jaipur"
    assert jaipur_resp.forecast[0].uncertainty_kw == pytest.approx(2.445, abs=1e-3)

    # 2. Shimla facility resolves to Shimla regional margin & coordinates
    shimla_req = dict(base_request, facility_id="hostel-shimla-01")
    shimla_resp = generate_forecast(shimla_req)
    assert shimla_resp.forecast_source == ForecastSource.ML
    assert shimla_resp.forecast[0].uncertainty_kw == pytest.approx(2.700, abs=1e-3)

    # 3. Unknown facility uses explicit conservative global fallback margin
    unknown_req = dict(base_request, facility_id="unknown-campus-99")
    unknown_resp = generate_forecast(unknown_req)
    assert unknown_resp.forecast_source == ForecastSource.ML
    assert unknown_resp.forecast[0].uncertainty_kw == pytest.approx(3.607, abs=1e-2)

    # 4. Backward compatibility when artifact_dir contains only single-city Jaipur files
    shutil.copy(MODEL_ARTIFACT_PATH, tmp_path / MODEL_ARTIFACT_PATH.name)
    shutil.copy(CALIBRATION_ARTIFACT_PATH, tmp_path / CALIBRATION_ARTIFACT_PATH.name)
    legacy_resp = generate_forecast(base_request, artifact_dir=tmp_path)
    assert legacy_resp.forecast_source == ForecastSource.ML
    assert legacy_resp.forecast[0].uncertainty_kw == pytest.approx(2.677, abs=1e-3)
