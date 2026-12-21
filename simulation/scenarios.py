"""Reproducible stress-test and operational scenarios for FrostGrid."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from data.prepare_data import (
    add_cyclical_features,
    add_temporal_features,
    add_weather_features,
)
from ml.config import (
    FACILITY_CAPACITY_KW,
    FACILITY_ID,
    HISTORY_HOURS,
    HORIZON_HOURS,
    TIMEZONE,
)
from simulation.config import (
    SCENARIOS_OUTPUT_DIR,
    SIMULATION_DATA_NOTICE,
    HostelSimulationConfig,
)
from simulation.hostel import build_flexible_appliance_requests, simulate_hostel_demand

SCENARIO_NAMES = (
    "normal_winter_day",
    "cold_wave",
    "near_capacity_demand",
    "baseline_overload",
    "unexpected_demand_spike",
    "missing_weather_forecast",
    "insufficient_historical_observations",
    "summer_peak_demand",
)


@dataclass(frozen=True)
class ScenarioResult:
    """Structured output for a single FrostGrid simulation scenario."""

    name: str
    description: str
    forecast_start: str
    recent_observations: list[dict[str, Any]]
    future_weather: list[dict[str, Any]] | None
    ground_truth_horizon: list[dict[str, Any]]
    flexible_requests: list[dict[str, Any]]
    metadata: dict[str, Any]


def _build_weather_window(
    start_ts: pd.Timestamp,
    total_hours: int,
    temp_profile: np.ndarray,
    humidity_profile: np.ndarray,
) -> pd.DataFrame:
    """Construct a preprocessed weather DataFrame for a synthetic scenario window."""
    timestamps = pd.date_range(start=start_ts, periods=total_hours, freq="h")
    raw_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_c": np.round(temp_profile, 2),
            "humidity_pct": np.clip(np.round(humidity_profile, 1), 5.0, 100.0),
        }
    )
    df = add_temporal_features(raw_df)
    df = add_weather_features(df)
    df = add_cyclical_features(df)
    return df


def _diurnal_profile(
    hours: np.ndarray,
    t_min: float,
    t_max: float,
    h_min: float,
    h_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth diurnal temperature and inverse relative humidity curves."""
    phase = 2.0 * np.pi * (hours - 5) / 24.0
    norm_wave = 0.5 * (1.0 - np.cos(phase))  # 0 at 05:00, 1 at 17:00
    temps = t_min + (t_max - t_min) * norm_wave
    humidity = h_max - (h_max - h_min) * norm_wave
    return temps, humidity


def generate_scenario(
    name: str,
    seed: int = 42,
) -> ScenarioResult:
    """Generate a reproducible named FrostGrid scenario.

    Args:
        name: One of ``SCENARIO_NAMES``.
        seed: Deterministic random seed.

    Returns:
        ``ScenarioResult`` containing history observations, optional future weather,
        ground-truth synthetic demand over the 24h horizon, and flexible requests.
    """
    if name not in SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario '{name}'. Expected one of {SCENARIO_NAMES}")

    history_hours = 48 if name == "insufficient_historical_observations" else HISTORY_HOURS
    total_hours = history_hours + HORIZON_HOURS

    if name == "summer_peak_demand":
        forecast_start = pd.Timestamp("2025-05-20 00:00:00", tz=TIMEZONE)
    else:
        forecast_start = pd.Timestamp("2025-01-15 00:00:00", tz=TIMEZONE)

    start_ts = forecast_start - pd.Timedelta(hours=history_hours)
    timestamps = pd.date_range(start=start_ts, periods=total_hours, freq="h")
    hours = timestamps.hour.to_numpy(dtype=float)

    if name in ("normal_winter_day", "missing_weather_forecast", "insufficient_historical_observations"):
        temps, hum = _diurnal_profile(hours, t_min=8.5, t_max=20.5, h_min=38.0, h_max=76.0)
        desc = "Typical Jaipur winter day with mild morning heating demand."
    elif name == "cold_wave":
        temps, hum = _diurnal_profile(hours, t_min=3.2, t_max=11.5, h_min=55.0, h_max=92.0)
        desc = "Severe winter cold wave driving strong non-controllable heating load."
    elif name == "near_capacity_demand":
        temps, hum = _diurnal_profile(hours, t_min=5.8, t_max=14.0, h_min=48.0, h_max=85.0)
        desc = "High winter demand approaching the 60 kW hostel capacity threshold."
    elif name == "baseline_overload":
        temps, hum = _diurnal_profile(hours, t_min=2.0, t_max=8.5, h_min=60.0, h_max=94.0)
        desc = "Extreme cold event where non-controllable baseline alone exceeds 60 kW."
    elif name == "unexpected_demand_spike":
        temps, hum = _diurnal_profile(hours, t_min=7.5, t_max=18.5, h_min=40.0, h_max=78.0)
        desc = "Normal winter day interrupted by an unexpected evening demand spike."
    else:  # summer_peak_demand
        temps, hum = _diurnal_profile(hours, t_min=31.0, t_max=45.8, h_min=14.0, h_max=38.0)
        desc = "Peak Jaipur summer heat driving high non-controllable cooling load."

    # Keep history realistic while focusing extreme conditions in the forecast horizon
    if name in ("cold_wave", "baseline_overload"):
        hist_temps, hist_hum = _diurnal_profile(
            hours[:history_hours], t_min=7.5, t_max=18.0, h_min=42.0, h_max=80.0
        )
        temps[:history_hours] = hist_temps
        hum[:history_hours] = hist_hum

    weather_df = _build_weather_window(start_ts, total_hours, temps, hum)
    cfg = HostelSimulationConfig(random_seed=seed)
    sim_df = simulate_hostel_demand(
        weather_df=weather_df,
        config=cfg,
        seed=seed,
        inject_spikes=False,
    )

    if name == "unexpected_demand_spike":
        # Inject a sharp 18 kW spike at evening peak hours 19-20 inside the forecast horizon
        spike_indices = [history_hours + 19, history_hours + 20]
        for idx in spike_indices:
            sim_df.loc[idx, "event_spike_kw"] = round(
                float(sim_df.loc[idx, "event_spike_kw"]) + 18.0, 3
            )
            sim_df.loc[idx, "actual_baseline_kw"] = round(
                float(sim_df.loc[idx, "actual_baseline_kw"]) + 18.0, 3
            )
            sim_df.loc[idx, "actual_total_kw"] = round(
                float(sim_df.loc[idx, "actual_baseline_kw"])
                + float(sim_df.loc[idx, "actual_flexible_kw"]),
                3,
            )
            sim_df.loc[idx, "baseline_overload"] = (
                sim_df.loc[idx, "actual_baseline_kw"] > FACILITY_CAPACITY_KW
            )
            sim_df.loc[idx, "total_overload"] = (
                sim_df.loc[idx, "actual_total_kw"] > FACILITY_CAPACITY_KW
            )

    if name == "near_capacity_demand":
        # Ensure horizon peak baseline lands cleanly in [52, 59] kW (near 60 kW capacity)
        horizon_slice = sim_df.iloc[history_hours:]
        peak_val = float(horizon_slice["actual_baseline_kw"].max())
        if peak_val < 52.0:
            boost = round(55.5 - peak_val, 3)
            peak_idx = int(horizon_slice["actual_baseline_kw"].idxmax())
            for offset in (-1, 0, 1):
                target_idx = peak_idx + offset
                if history_hours <= target_idx < total_hours:
                    scale = 1.0 if offset == 0 else 0.7
                    delta = round(boost * scale, 3)
                    sim_df.loc[target_idx, "heating_kw"] = round(
                        float(sim_df.loc[target_idx, "heating_kw"]) + delta, 3
                    )
                    sim_df.loc[target_idx, "actual_baseline_kw"] = round(
                        float(sim_df.loc[target_idx, "actual_baseline_kw"]) + delta, 3
                    )
                    sim_df.loc[target_idx, "actual_total_kw"] = round(
                        float(sim_df.loc[target_idx, "actual_baseline_kw"])
                        + float(sim_df.loc[target_idx, "actual_flexible_kw"]),
                        3,
                    )

    hist_df = sim_df.iloc[:history_hours]
    fut_df = sim_df.iloc[history_hours:]

    recent_observations = [
        {
            "timestamp": row["timestamp"].isoformat(),
            "actual_baseline_kw": float(row["actual_baseline_kw"]),
        }
        for _, row in hist_df.iterrows()
    ]

    future_weather: list[dict[str, Any]] | None
    if name == "missing_weather_forecast":
        future_weather = None
    else:
        future_weather = [
            {
                "timestamp": row["timestamp"].isoformat(),
                "temperature_c": float(row["temperature_c"]),
                "humidity_pct": float(row["humidity_pct"]),
            }
            for _, row in fut_df.iterrows()
        ]

    ground_truth_horizon = [
        {
            "timestamp": row["timestamp"].isoformat(),
            "actual_baseline_kw": float(row["actual_baseline_kw"]),
            "actual_flexible_kw": float(row["actual_flexible_kw"]),
            "actual_total_kw": float(row["actual_total_kw"]),
        }
        for _, row in fut_df.iterrows()
    ]

    flexible_requests = build_flexible_appliance_requests(
        horizon_start=forecast_start.to_pydatetime(),
        horizon_hours=HORIZON_HOURS,
    )

    metadata = {
        "scenario_name": name,
        "facility_id": FACILITY_ID,
        "capacity_kw": FACILITY_CAPACITY_KW,
        "is_synthetic": True,
        "notice": SIMULATION_DATA_NOTICE,
        "random_seed": seed,
        "history_hours": history_hours,
        "horizon_hours": HORIZON_HOURS,
        "horizon_baseline_peak_kw": round(float(fut_df["actual_baseline_kw"].max()), 3),
        "horizon_total_peak_kw": round(float(fut_df["actual_total_kw"].max()), 3),
        "has_weather_forecast": future_weather is not None,
    }

    return ScenarioResult(
        name=name,
        description=desc,
        forecast_start=forecast_start.isoformat(),
        recent_observations=recent_observations,
        future_weather=future_weather,
        ground_truth_horizon=ground_truth_horizon,
        flexible_requests=flexible_requests,
        metadata=metadata,
    )


def export_all_scenarios(seed: int = 42) -> list[str]:
    """Generate and export all predefined scenarios under data/processed/scenarios/."""
    SCENARIOS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []

    for name in SCENARIO_NAMES:
        result = generate_scenario(name=name, seed=seed)
        payload = {
            "name": result.name,
            "description": result.description,
            "forecast_start": result.forecast_start,
            "metadata": result.metadata,
            "recent_observations": result.recent_observations,
            "future_weather": result.future_weather,
            "ground_truth_horizon": result.ground_truth_horizon,
            "flexible_requests": result.flexible_requests,
        }
        out_path = SCENARIOS_OUTPUT_DIR / f"{name}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        exported.append(str(out_path))

    return exported


if __name__ == "__main__":
    files = export_all_scenarios()
    print(f"Exported {len(files)} scenarios to {SCENARIOS_OUTPUT_DIR}")
