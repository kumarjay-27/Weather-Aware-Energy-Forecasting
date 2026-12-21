"""Physically plausible hostel electricity simulation model."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from data.locations import LocationSpec, get_location
from simulation.config import (
    DEFAULT_FLEXIBLE_APPLIANCES,
    FlexibleApplianceSpec,
    HostelSimulationConfig,
)

# Hourly diurnal profiles (24 values, index = hour 0..23)
_LIGHTING_FACTOR = np.array(
    [
        0.18, 0.14, 0.12, 0.12, 0.16, 0.30,
        0.55, 0.45, 0.25, 0.15, 0.12, 0.12,
        0.12, 0.12, 0.14, 0.18, 0.32, 0.62,
        0.92, 1.00, 0.98, 0.88, 0.65, 0.35,
    ],
    dtype=float,
)

_WEEKDAY_OCCUPANCY_FACTOR = np.array(
    [
        0.34, 0.28, 0.25, 0.24, 0.26, 0.38,
        0.65, 0.86, 0.72, 0.42, 0.32, 0.30,
        0.40, 0.45, 0.36, 0.38, 0.55, 0.78,
        0.92, 1.00, 0.98, 0.90, 0.72, 0.50,
    ],
    dtype=float,
)

_WEEKEND_OCCUPANCY_FACTOR = np.array(
    [
        0.40, 0.33, 0.28, 0.26, 0.26, 0.30,
        0.42, 0.60, 0.78, 0.82, 0.76, 0.72,
        0.74, 0.70, 0.64, 0.62, 0.70, 0.82,
        0.92, 0.98, 0.96, 0.90, 0.78, 0.56,
    ],
    dtype=float,
)

_NETWORKING_FACTOR = np.array(
    [
        0.82, 0.72, 0.65, 0.62, 0.62, 0.68,
        0.80, 0.88, 0.84, 0.76, 0.74, 0.75,
        0.78, 0.78, 0.76, 0.80, 0.88, 0.96,
        1.02, 1.08, 1.12, 1.10, 1.02, 0.92,
    ],
    dtype=float,
)

_HEATING_ACTIVITY_FACTOR = np.array(
    [
        0.95, 0.98, 1.00, 1.00, 1.02, 1.10,
        1.28, 1.34, 1.15, 0.82, 0.68, 0.62,
        0.60, 0.60, 0.64, 0.72, 0.86, 1.04,
        1.18, 1.25, 1.22, 1.14, 1.04, 0.98,
    ],
    dtype=float,
)

_COOLING_ACTIVITY_FACTOR = np.array(
    [
        0.78, 0.72, 0.68, 0.65, 0.64, 0.66,
        0.72, 0.78, 0.82, 0.86, 0.94, 1.04,
        1.12, 1.18, 1.22, 1.24, 1.20, 1.16,
        1.12, 1.08, 1.02, 0.96, 0.90, 0.84,
    ],
    dtype=float,
)


def build_flexible_appliance_requests(
    horizon_start: datetime,
    horizon_hours: int = 24,
    appliances: tuple[FlexibleApplianceSpec, ...] = DEFAULT_FLEXIBLE_APPLIANCES,
) -> list[dict[str, Any]]:
    """Build concrete time-windowed flexible appliance requests for a planning horizon.

    Args:
        horizon_start: Timezone-aware start timestamp of the scheduling horizon.
        horizon_hours: Planning horizon length in hours.
        appliances: Tuple of flexible appliance specifications.

    Returns:
        List of structured appliance request dictionaries aligned with optimisation needs.
    """
    if horizon_start.tzinfo is None:
        raise ValueError("horizon_start must be timezone-aware")
    if horizon_hours <= 0:
        raise ValueError("horizon_hours must be positive")

    month = horizon_start.month
    day_anchor = horizon_start.replace(minute=0, second=0, microsecond=0)
    requests: list[dict[str, Any]] = []

    for spec in appliances:
        if (
            spec.seasonal_active_months is not None
            and month not in spec.seasonal_active_months
        ):
            continue

        earliest_dt = day_anchor.replace(hour=spec.earliest_start_hour)
        if earliest_dt < day_anchor:
            earliest_dt += timedelta(days=1)

        latest_end_dt = day_anchor.replace(hour=spec.latest_end_hour)
        if latest_end_dt <= earliest_dt:
            latest_end_dt += timedelta(days=1)

        earliest_slot = int((earliest_dt - day_anchor).total_seconds() // 3600)
        latest_end_slot = int((latest_end_dt - day_anchor).total_seconds() // 3600)

        if latest_end_slot <= 0 or earliest_slot >= horizon_hours:
            continue

        latest_end_slot = min(latest_end_slot, horizon_hours)
        latest_start_slot = latest_end_slot - spec.duration_slots
        if latest_start_slot < earliest_slot:
            continue

        requests.append(
            {
                "appliance_id": spec.appliance_id,
                "name": spec.name,
                "power_kw": spec.power_kw,
                "duration_slots": spec.duration_slots,
                "earliest_start_slot": earliest_slot,
                "latest_permissible_slot": latest_start_slot,
                "latest_end_slot": latest_end_slot,
                "earliest_start": (
                    day_anchor + timedelta(hours=earliest_slot)
                ).isoformat(),
                "latest_end": (
                    day_anchor + timedelta(hours=latest_end_slot)
                ).isoformat(),
                "priority": spec.priority,
                "interruptible": spec.interruptible,
                "energy_kwh": round(spec.power_kw * spec.duration_slots, 3),
            }
        )

    return requests


def _compute_flexible_schedule_series(
    hours: np.ndarray,
    months: np.ndarray,
    is_weekend: np.ndarray,
    rng: np.random.Generator,
    appliances: tuple[FlexibleApplianceSpec, ...],
) -> np.ndarray:
    """Simulate unoptimised flexible appliance demand separately from baseline.

    Note:
        Flexible appliances represent controllable/deferrable equipment that is
        never counted inside ``actual_baseline_kw``.
    """
    n = len(hours)
    flexible_kw = np.zeros(n, dtype=float)

    # Generate small day-to-day start-hour jitter (+0 or +1 hour) per day block
    n_days = (n + 23) // 24
    for spec in appliances:
        day_jitter = rng.integers(0, 2, size=n_days)
        # Washing machines run mostly ~80% of days (more often on weekends)
        run_prob_weekday = 0.75 if "washing" in spec.appliance_id else 0.95
        run_draws = rng.random(size=n_days)

        day_idx = np.arange(n) // 24
        active_day = np.ones(n, dtype=bool)
        if spec.seasonal_active_months is not None:
            active_day &= np.isin(months, spec.seasonal_active_months)

        threshold = np.where(is_weekend == 1, 0.98, run_prob_weekday)
        active_day &= run_draws[day_idx] < threshold

        start_hr = (spec.default_start_hour + day_jitter[day_idx]) % 24
        max_valid_start = max(
            spec.earliest_start_hour,
            spec.latest_end_hour - spec.duration_slots,
        )
        start_hr = np.minimum(start_hr, max_valid_start)
        end_hr = start_hr + spec.duration_slots

        in_window = (hours >= start_hr) & (hours < end_hr)
        flexible_kw += np.where(active_day & in_window, spec.power_kw, 0.0)

    return np.round(flexible_kw, 3)


def simulate_hostel_demand(
    weather_df: pd.DataFrame,
    config: HostelSimulationConfig | None = None,
    appliances: tuple[FlexibleApplianceSpec, ...] = DEFAULT_FLEXIBLE_APPLIANCES,
    seed: int | None = None,
    inject_spikes: bool = True,
    location_spec: LocationSpec | None = None,
) -> pd.DataFrame:
    """Simulate hourly non-controllable baseline, flexible, and total demand.

    Enforces ``actual_total_kw = actual_baseline_kw + actual_flexible_kw`` without
    double-counting flexible appliances or clipping demand at facility capacity.
    When ``location_spec`` is provided, applies documented synthetic regional
    scaling and deterministic location-specific random seeding.

    Args:
        weather_df: Preprocessed weather dataframe with timestamp, temperature_c,
            humidity_pct, hour, day_of_week, month, is_weekend, heating_degree,
            cooling_degree.
        config: Simulation physical parameters. Defaults to HostelSimulationConfig().
        appliances: Flexible appliance specs for separate flexible demand generation.
        seed: Optional random seed overriding ``config.random_seed``.
        inject_spikes: Whether to include occasional unexpected demand events.
        location_spec: Optional regional metadata for multi-region simulation.

    Returns:
        DataFrame containing weather columns, component breakdowns, and synthetic
        demand targets (``actual_baseline_kw``, ``actual_flexible_kw``,
        ``actual_total_kw``).
    """
    base_cfg = config or HostelSimulationConfig()
    if location_spec is not None:
        cfg = replace(
            base_cfg,
            facility_id=location_spec.default_facility_id,
            random_seed=base_cfg.random_seed + location_spec.seed_offset,
            occupancy_peak_kw=base_cfg.occupancy_peak_kw * location_spec.occupancy_scale,
            heating_kw_per_hdd=base_cfg.heating_kw_per_hdd * location_spec.heating_scale,
            cooling_kw_per_cdd=base_cfg.cooling_kw_per_cdd * location_spec.cooling_scale,
        )
        regional_appliances = tuple(
            replace(app, seasonal_active_months=location_spec.water_heater_months)
            if "water-heater" in app.appliance_id
            else app
            for app in appliances
        )
    else:
        cfg = base_cfg
        regional_appliances = appliances

    effective_seed = cfg.random_seed if seed is None else seed
    rng = np.random.default_rng(effective_seed)

    required = {
        "timestamp",
        "temperature_c",
        "humidity_pct",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "heating_degree",
        "cooling_degree",
    }
    missing = required - set(weather_df.columns)
    if missing:
        raise ValueError(f"Missing required weather columns for simulation: {sorted(missing)}")

    df = weather_df.copy().reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise ValueError("Cannot simulate demand on an empty weather dataframe")

    hours = df["hour"].to_numpy(dtype=int)
    months = df["month"].to_numpy(dtype=int)
    is_weekend = df["is_weekend"].to_numpy(dtype=int)
    temp_c = df["temperature_c"].to_numpy(dtype=float)
    humidity_pct = df["humidity_pct"].to_numpy(dtype=float)
    hdd = df["heating_degree"].to_numpy(dtype=float)
    cdd = df["cooling_degree"].to_numpy(dtype=float)

    # 1. Always-on essential, networking, and refrigeration loads
    essential_kw = np.full(n, cfg.essential_base_kw, dtype=float)
    networking_kw = cfg.networking_base_kw * _NETWORKING_FACTOR[hours]
    refrigeration_kw = (
        cfg.refrigeration_base_kw
        + cfg.refrigeration_temp_coeff_kw_per_c * np.maximum(0.0, temp_c - 15.0)
    )

    # 2. Lighting and occupancy-driven non-controllable consumption
    lighting_kw = cfg.lighting_min_kw + (
        cfg.lighting_peak_kw - cfg.lighting_min_kw
    ) * _LIGHTING_FACTOR[hours]

    occ_factor = np.where(
        is_weekend == 1,
        _WEEKEND_OCCUPANCY_FACTOR[hours],
        _WEEKDAY_OCCUPANCY_FACTOR[hours],
    )
    occupancy_kw = cfg.occupancy_peak_kw * occ_factor

    # 3. Non-controllable weather-driven heating & cooling
    # Cold-wave quadratic term models extra plug-in resistance heaters at low temperatures
    excess_hdd = np.maximum(0.0, hdd - cfg.heating_cold_wave_threshold_hdd)
    heating_kw = (
        cfg.heating_kw_per_hdd * hdd + cfg.heating_cold_wave_quad_coeff * (excess_hdd ** 2)
    ) * _HEATING_ACTIVITY_FACTOR[hours]

    humidity_multiplier = 1.0 + cfg.cooling_humidity_coeff * np.maximum(
        0.0, humidity_pct - 40.0
    )
    cooling_kw = (
        cfg.cooling_kw_per_cdd * cdd * humidity_multiplier * _COOLING_ACTIVITY_FACTOR[hours]
    )

    # 4. Autocorrelated stochastic fluctuations (AR(1))
    innovations = rng.normal(
        0.0,
        cfg.noise_std_kw * np.sqrt(1.0 - cfg.ar1_persistence ** 2),
        size=n,
    )
    ar1_noise = np.zeros(n, dtype=float)
    for idx in range(1, n):
        ar1_noise[idx] = cfg.ar1_persistence * ar1_noise[idx - 1] + innovations[idx]

    # 5. Occasional unexpected demand events (e.g., exam night / cold snap heaters)
    event_spike_kw = np.zeros(n, dtype=float)
    if inject_spikes:
        spike_mask = rng.random(size=n) < cfg.spike_probability
        spike_magnitudes = rng.uniform(cfg.spike_min_kw, cfg.spike_max_kw, size=n)
        event_spike_kw = np.where(spike_mask, spike_magnitudes, 0.0)

    # Sum non-controllable components; clip only at 0 (never clip at facility capacity!)
    raw_baseline = (
        essential_kw
        + networking_kw
        + refrigeration_kw
        + lighting_kw
        + occupancy_kw
        + heating_kw
        + cooling_kw
        + ar1_noise
        + event_spike_kw
    )
    actual_baseline_kw = np.round(np.maximum(0.0, raw_baseline), 3)

    # 6. Separate flexible appliance load (never included in actual_baseline_kw)
    actual_flexible_kw = _compute_flexible_schedule_series(
        hours=hours,
        months=months,
        is_weekend=is_weekend,
        rng=rng,
        appliances=regional_appliances,
    )

    actual_total_kw = np.round(actual_baseline_kw + actual_flexible_kw, 3)

    df["facility_id"] = cfg.facility_id
    df["capacity_kw"] = cfg.capacity_kw
    df["is_synthetic"] = True
    df["essential_kw"] = np.round(essential_kw, 3)
    df["lighting_kw"] = np.round(lighting_kw, 3)
    df["networking_kw"] = np.round(networking_kw, 3)
    df["refrigeration_kw"] = np.round(refrigeration_kw, 3)
    df["heating_kw"] = np.round(heating_kw, 3)
    df["cooling_kw"] = np.round(cooling_kw, 3)
    df["occupancy_kw"] = np.round(occupancy_kw, 3)
    df["event_spike_kw"] = np.round(event_spike_kw, 3)
    df["noise_kw"] = np.round(ar1_noise, 3)
    df["actual_baseline_kw"] = actual_baseline_kw
    df["actual_flexible_kw"] = actual_flexible_kw
    df["actual_total_kw"] = actual_total_kw
    df["baseline_overload"] = df["actual_baseline_kw"] > cfg.capacity_kw
    df["total_overload"] = df["actual_total_kw"] > cfg.capacity_kw

    if location_spec is not None:
        df["location_id"] = location_spec.location_id
        df["climate_zone"] = location_spec.climate_zone
        if "latitude" not in df.columns:
            df["latitude"] = location_spec.latitude
        if "longitude" not in df.columns:
            df["longitude"] = location_spec.longitude
        if "elevation_m" not in df.columns:
            df["elevation_m"] = location_spec.default_elevation_m

    return df


def simulate_multiregion_hostel_demand(
    weather_df: pd.DataFrame,
    base_config: HostelSimulationConfig | None = None,
) -> pd.DataFrame:
    """Independently simulate synthetic hostel electricity demand for each location."""
    if "location_id" not in weather_df.columns:
        raise ValueError("Multi-region weather_df must contain 'location_id'")

    frames: list[pd.DataFrame] = []
    for loc_id, loc_weather in weather_df.groupby("location_id", sort=False):
        spec = get_location(str(loc_id))
        loc_sim = simulate_hostel_demand(
            weather_df=loc_weather.sort_values("timestamp"),
            config=base_config,
            location_spec=spec,
        )
        frames.append(loc_sim)

    return pd.concat(frames, ignore_index=True)
