"""Automated tests for FrostGrid hostel simulation, scenarios, and telemetry."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from data.prepare_data import PROCESSED_FILE
from ml.config import FACILITY_CAPACITY_KW, HISTORY_HOURS, HORIZON_HOURS
from simulation.config import (
    DEFAULT_FLEXIBLE_APPLIANCES,
    HOSTEL_SIMULATION_FILE,
    HOSTEL_SIMULATION_METADATA_FILE,
    FlexibleApplianceSpec,
)
from simulation.generator import validate_simulated_demand
from simulation.hostel import build_flexible_appliance_requests, simulate_hostel_demand
from simulation.scenarios import SCENARIO_NAMES, generate_scenario
from simulation.telemetry import (
    dataframe_to_telemetry_records,
    extract_forecast_observations,
)


def _load_sample_weather(n_rows: int = 240) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_FILE, nrows=n_rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(
        "Asia/Kolkata"
    )
    return df


def test_simulation_reproducibility() -> None:
    """Identical inputs and seed produce bit-identical simulation results."""
    weather = _load_sample_weather()
    df_a = simulate_hostel_demand(weather, seed=42)
    df_b = simulate_hostel_demand(weather, seed=42)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_baseline_and_flexible_separation() -> None:
    """Changing flexible appliances must not alter actual_baseline_kw."""
    weather = _load_sample_weather()
    alt_appliances = (
        FlexibleApplianceSpec(
            appliance_id="giant-pump",
            name="Giant Pump",
            power_kw=25.0,
            duration_slots=4,
            earliest_start_hour=10,
            latest_end_hour=18,
            priority=1,
            interruptible=False,
            default_start_hour=11,
        ),
    )

    df_default = simulate_hostel_demand(weather, seed=42)
    df_alt = simulate_hostel_demand(weather, appliances=alt_appliances, seed=42)

    assert np.allclose(
        df_default["actual_baseline_kw"], df_alt["actual_baseline_kw"]
    )
    assert not np.allclose(
        df_default["actual_flexible_kw"], df_alt["actual_flexible_kw"]
    )


def test_historical_dataset_integrity_and_invariants() -> None:
    """Verify full 26,304-row dataset invariants, checksums, and overload visibility."""
    assert HOSTEL_SIMULATION_FILE.exists()
    assert HOSTEL_SIMULATION_METADATA_FILE.exists()

    meta = json.loads(
        HOSTEL_SIMULATION_METADATA_FILE.read_text(encoding="utf-8")
    )
    actual_sha = hashlib.sha256(
        HOSTEL_SIMULATION_FILE.read_bytes()
    ).hexdigest()

    assert actual_sha == meta["dataset_sha256"]
    assert meta["is_synthetic"] is True
    assert meta["records"] == 26304

    df = pd.read_csv(HOSTEL_SIMULATION_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(
        "Asia/Kolkata"
    )
    validate_simulated_demand(df, expected_records=26304)

    # Confirm overload conditions remain visible and unclipped above 60 kW
    assert (df["actual_total_kw"] > FACILITY_CAPACITY_KW).any()


def test_flexible_appliance_requests_structure() -> None:
    """Verify generated flexible requests fall inside the horizon with valid slots."""
    start = pd.Timestamp("2025-01-15 00:00:00", tz="Asia/Kolkata").to_pydatetime()
    requests = build_flexible_appliance_requests(start, horizon_hours=HORIZON_HOURS)
    assert len(requests) == len(DEFAULT_FLEXIBLE_APPLIANCES)

    for req in requests:
        assert req["power_kw"] > 0
        assert req["duration_slots"] >= 1
        assert 0 <= req["earliest_start_slot"] <= req["latest_permissible_slot"]
        assert req["latest_end_slot"] <= HORIZON_HOURS


def test_all_named_scenarios() -> None:
    """Verify all 8 scenarios produce coherent, distinct operational test cases."""
    assert len(SCENARIO_NAMES) == 8

    cold = generate_scenario("cold_wave")
    assert cold.metadata["horizon_baseline_peak_kw"] > 45.0
    assert len(cold.recent_observations) == HISTORY_HOURS
    assert cold.future_weather is not None
    assert len(cold.future_weather) == HORIZON_HOURS

    near_cap = generate_scenario("near_capacity_demand")
    assert 50.0 <= near_cap.metadata["horizon_baseline_peak_kw"] <= FACILITY_CAPACITY_KW

    overload = generate_scenario("baseline_overload")
    assert overload.metadata["horizon_baseline_peak_kw"] > FACILITY_CAPACITY_KW

    summer = generate_scenario("summer_peak_demand")
    assert summer.metadata["horizon_baseline_peak_kw"] > 45.0

    spike = generate_scenario("unexpected_demand_spike")
    normal = generate_scenario("normal_winter_day")
    assert (
        spike.metadata["horizon_baseline_peak_kw"]
        > normal.metadata["horizon_baseline_peak_kw"]
    )

    missing_wx = generate_scenario("missing_weather_forecast")
    assert missing_wx.future_weather is None

    short_hist = generate_scenario("insufficient_historical_observations")
    assert 24 <= len(short_hist.recent_observations) < HISTORY_HOURS


def test_telemetry_consistency_and_validation() -> None:
    """Verify telemetry stream conversion and validation guards."""
    weather = _load_sample_weather(n_rows=48)
    sim_df = simulate_hostel_demand(weather, seed=7)
    records = dataframe_to_telemetry_records(sim_df)

    assert len(records) == 48
    assert all(rec["is_synthetic"] is True for rec in records)
    for rec in records:
        assert np.isclose(
            rec["actual_total_kw"],
            rec["actual_baseline_kw"] + rec["actual_flexible_kw"],
            atol=1e-3,
        )

    obs = extract_forecast_observations(records, lookback_hours=24)
    assert len(obs) == 24
    assert set(obs[0].keys()) == {"timestamp", "actual_baseline_kw"}

    bad_df = sim_df.copy()
    bad_df.loc[0, "actual_total_kw"] += 5.0
    with pytest.raises(ValueError, match="does not equal"):
        dataframe_to_telemetry_records(bad_df)
