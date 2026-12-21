"""Minimal end-to-end FrostGrid ML, Data, and Simulation pipeline demo."""

from __future__ import annotations

import json

from data.prepare_data import main as run_weather_preprocessing
from ml.predict import generate_forecast
from ml.train import train_and_save_model
from ml.uncertainty import (
    calibrate_and_save,
    compute_available_capacity,
    compute_safe_baseline,
)
from simulation.generator import generate_historical_simulation
from simulation.scenarios import generate_scenario


def run_end_to_end_demo() -> None:
    """Execute: Weather preprocessing -> Simulation -> Training -> Calibration -> Inference."""
    print("[1/6] Running weather preprocessing & checksum verification...")
    run_weather_preprocessing()

    print("\n[2/6] Running deterministic hostel electricity simulation (26,304 hours)...")
    sim_df, sim_meta = generate_historical_simulation()
    print(f"Simulated {len(sim_df):,} hourly records (SHA-256: {sim_meta['dataset_sha256'][:16]}...)")

    print("\n[3/6] Training RandomForestRegressor on chronological 70% train split...")
    _, train_meta = train_and_save_model()
    print(
        f"Model trained in {train_meta['training_duration_seconds']}s | "
        f"Artifact: {train_meta['artifact_size_mb']} MB"
    )

    print("\n[4/6] Calibrating one-sided 95% uncertainty margins on validation slice...")
    calib = calibrate_and_save()
    print(
        f"Calibrated margins: ML=+{calib['margins_kw']['ml']} kW, "
        f"Seasonal Naive=+{calib['margins_kw']['seasonal_naive']} kW"
    )

    print("\n[5/6] Building sample ForecastRequest from 'cold_wave' scenario...")
    scenario = generate_scenario("cold_wave")
    request_payload = {
        "schema_version": "1.0",
        "facility_id": "hostel-01",
        "forecast_start": scenario.forecast_start,
        "timezone": "Asia/Kolkata",
        "slot_minutes": 60,
        "horizon_hours": 24,
        "capacity_kw": 60.0,
        "recent_observations": scenario.recent_observations,
        "future_weather": scenario.future_weather,
    }

    print("[6/6] Calling generate_forecast(request)...")
    response = generate_forecast(request_payload)
    print(
        f"Forecast ID: {response.forecast_id} | Source: {response.forecast_source.value} | "
        f"Slots: {len(response.forecast)}"
    )

    print("\nFirst 4 forecast slots & optimiser available capacity:")
    for slot in response.forecast[:4]:
        safe_kw = compute_safe_baseline(slot.baseline_kw, slot.uncertainty_kw)
        avail_kw = compute_available_capacity(slot.capacity_kw, safe_kw)
        print(
            f"  {slot.timestamp.isoformat()} | baseline={slot.baseline_kw:6.2f} kW | "
            f"+unc={slot.uncertainty_kw:5.2f} kW | safe={safe_kw:6.2f} kW | "
            f"available={avail_kw:6.2f} kW"
        )

    print("\nSample flexible appliance requests for optimisation:")
    print(json.dumps(scenario.flexible_requests[:2], indent=2))

    print("\n[Multi-Region Check] Generating forecasts across regional facilities:")
    for fid in ("hostel-01", "hostel-shimla-01", "hostel-mumbai-01", "unknown-campus-99"):
        reg_req = dict(request_payload, facility_id=fid)
        reg_resp = generate_forecast(reg_req)
        slot0 = reg_resp.forecast[0]
        print(
            f"  facility={fid:18s} | model={reg_resp.model_version} | "
            f"slot0_base={slot0.baseline_kw:6.2f} kW | unc=+{slot0.uncertainty_kw:5.3f} kW"
        )


if __name__ == "__main__":
    run_end_to_end_demo()
