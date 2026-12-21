"""Generate reproducible 3-year synthetic hostel demand dataset from processed weather."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from data.locations import LOCATION_REGISTRY
from data.prepare_data import (
    MULTILOCATION_PROCESSED_FILE,
    MULTILOCATION_PROCESSED_METADATA_FILE,
    PROCESSED_FILE,
    PROCESSED_METADATA_FILE,
)
from ml.config import METADATA_DIR, PROCESSED_DATA_DIR, TIMEZONE
from simulation.config import (
    DEFAULT_FLEXIBLE_APPLIANCES,
    HOSTEL_SIMULATION_FILE,
    HOSTEL_SIMULATION_METADATA_FILE,
    MULTILOCATION_SIMULATION_FILE,
    MULTILOCATION_SIMULATION_METADATA_FILE,
    SIMULATION_DATA_NOTICE,
    HostelSimulationConfig,
)
from simulation.hostel import simulate_hostel_demand, simulate_multiregion_hostel_demand


def load_verified_processed_weather() -> tuple[pd.DataFrame, dict]:
    """Load preprocessed weather CSV and verify its SHA-256 against metadata."""
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            "Processed weather dataset missing. Run `python -m data.prepare_data` first."
        )
    if not PROCESSED_METADATA_FILE.exists():
        raise FileNotFoundError("Processed weather metadata missing.")

    metadata = json.loads(PROCESSED_METADATA_FILE.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(PROCESSED_FILE.read_bytes()).hexdigest()
    if actual_sha != metadata["processed_sha256"]:
        raise ValueError("Processed weather dataset checksum mismatch")

    df = pd.read_csv(PROCESSED_FILE)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="raise", utc=True
    ).dt.tz_convert(TIMEZONE)

    return df, metadata


def validate_simulated_demand(df: pd.DataFrame, expected_records: int) -> None:
    """Verify simulation invariants: continuity, non-negativity, and demand decomposition."""
    if len(df) != expected_records:
        raise ValueError(
            f"Simulated record count mismatch: expected {expected_records}, got {len(df)}"
        )

    if df.isna().any().any():
        raise ValueError("Simulated dataset contains missing values")

    if "location_id" in df.columns:
        if df.duplicated(subset=["location_id", "timestamp"]).any():
            raise ValueError("Simulated dataset contains duplicate (location_id, timestamp)")
        for loc_id, grp in df.groupby("location_id", sort=False):
            if not grp["timestamp"].is_monotonic_increasing:
                raise ValueError(f"Timestamps not strictly chronological for {loc_id}")
            diffs = grp["timestamp"].diff().dropna()
            if not (diffs == pd.Timedelta(hours=1)).all():
                raise ValueError(f"Non-contiguous hourly intervals for {loc_id}")
    else:
        if df["timestamp"].duplicated().any():
            raise ValueError("Simulated dataset contains duplicate timestamps")
        if not df["timestamp"].is_monotonic_increasing:
            raise ValueError("Simulated timestamps are not strictly chronological")
        diffs = df["timestamp"].diff().dropna()
        if not (diffs == pd.Timedelta(hours=1)).all():
            raise ValueError("Simulated timestamps are not contiguous hourly intervals")

    demand_cols = [
        "essential_kw",
        "lighting_kw",
        "networking_kw",
        "refrigeration_kw",
        "heating_kw",
        "cooling_kw",
        "occupancy_kw",
        "event_spike_kw",
        "actual_baseline_kw",
        "actual_flexible_kw",
        "actual_total_kw",
    ]
    for col in demand_cols:
        if (df[col] < 0).any():
            raise ValueError(f"Negative synthetic demand detected in column {col}")

    if not np.allclose(
        df["actual_total_kw"],
        df["actual_baseline_kw"] + df["actual_flexible_kw"],
        atol=1e-3,
    ):
        raise ValueError("actual_total_kw != actual_baseline_kw + actual_flexible_kw")

    if not df["is_synthetic"].all():
        raise ValueError("All simulated rows must be marked is_synthetic=True")


def generate_historical_simulation(
    config: HostelSimulationConfig | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run full historical simulation and persist dataset + provenance metadata."""
    cfg = config or HostelSimulationConfig()
    weather_df, weather_meta = load_verified_processed_weather()

    sim_df = simulate_hostel_demand(
        weather_df=weather_df,
        config=cfg,
        appliances=DEFAULT_FLEXIBLE_APPLIANCES,
        seed=seed,
    )
    validate_simulated_demand(sim_df, expected_records=weather_meta["records"])

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    sim_df.to_csv(HOSTEL_SIMULATION_FILE, index=False)
    sim_sha = hashlib.sha256(HOSTEL_SIMULATION_FILE.read_bytes()).hexdigest()

    metadata = {
        "dataset_name": "FrostGrid Synthetic Hostel Demand 2023-2025",
        "data_type": "synthetic_electricity_demand",
        "is_synthetic": True,
        "notice": SIMULATION_DATA_NOTICE,
        "source_weather_dataset": weather_meta["dataset_name"],
        "source_weather_sha256": weather_meta["processed_sha256"],
        "raw_weather_sha256": weather_meta["source_sha256"],
        "dataset_sha256": sim_sha,
        "records": len(sim_df),
        "feature_count": len(sim_df.columns),
        "columns": list(sim_df.columns),
        "random_seed": cfg.random_seed if seed is None else seed,
        "simulation_parameters": asdict(cfg),
        "flexible_appliances": [asdict(app) for app in DEFAULT_FLEXIBLE_APPLIANCES],
        "summary_statistics": {
            "baseline_kw_min": round(float(sim_df["actual_baseline_kw"].min()), 3),
            "baseline_kw_mean": round(float(sim_df["actual_baseline_kw"].mean()), 3),
            "baseline_kw_max": round(float(sim_df["actual_baseline_kw"].max()), 3),
            "flexible_kw_mean": round(float(sim_df["actual_flexible_kw"].mean()), 3),
            "flexible_kw_max": round(float(sim_df["actual_flexible_kw"].max()), 3),
            "total_kw_min": round(float(sim_df["actual_total_kw"].min()), 3),
            "total_kw_mean": round(float(sim_df["actual_total_kw"].mean()), 3),
            "total_kw_max": round(float(sim_df["actual_total_kw"].max()), 3),
            "baseline_overload_hours": int(sim_df["baseline_overload"].sum()),
            "total_overload_hours": int(sim_df["total_overload"].sum()),
            "near_capacity_hours_ge_50kw": int(
                (sim_df["actual_baseline_kw"] >= 50.0).sum()
            ),
        },
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "validation_status": "passed",
    }

    HOSTEL_SIMULATION_METADATA_FILE.write_text(
        json.dumps(metadata, indent=4), encoding="utf-8"
    )
    return sim_df, metadata


def _summarize_demand(sim_df: pd.DataFrame) -> dict:
    return {
        "baseline_kw_min": round(float(sim_df["actual_baseline_kw"].min()), 3),
        "baseline_kw_mean": round(float(sim_df["actual_baseline_kw"].mean()), 3),
        "baseline_kw_max": round(float(sim_df["actual_baseline_kw"].max()), 3),
        "flexible_kw_mean": round(float(sim_df["actual_flexible_kw"].mean()), 3),
        "flexible_kw_max": round(float(sim_df["actual_flexible_kw"].max()), 3),
        "total_kw_min": round(float(sim_df["actual_total_kw"].min()), 3),
        "total_kw_mean": round(float(sim_df["actual_total_kw"].mean()), 3),
        "total_kw_max": round(float(sim_df["actual_total_kw"].max()), 3),
        "baseline_overload_hours": int(sim_df["baseline_overload"].sum()),
        "total_overload_hours": int(sim_df["total_overload"].sum()),
        "near_capacity_hours_ge_50kw": int(
            (sim_df["actual_baseline_kw"] >= 50.0).sum()
        ),
    }


def generate_multiregion_simulation(
    config: HostelSimulationConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Generate 6-city synthetic hostel demand dataset and provenance metadata."""
    if not (
        MULTILOCATION_PROCESSED_FILE.exists()
        and MULTILOCATION_PROCESSED_METADATA_FILE.exists()
    ):
        raise FileNotFoundError(
            "Multi-location weather dataset missing. Run `python -m data.prepare_data` first."
        )

    weather_meta = json.loads(
        MULTILOCATION_PROCESSED_METADATA_FILE.read_text(encoding="utf-8")
    )
    actual_sha = hashlib.sha256(
        MULTILOCATION_PROCESSED_FILE.read_bytes()
    ).hexdigest()
    if actual_sha != weather_meta["processed_sha256"]:
        raise ValueError("Multi-location processed weather checksum mismatch")

    weather_df = pd.read_csv(MULTILOCATION_PROCESSED_FILE)
    weather_df["timestamp"] = pd.to_datetime(
        weather_df["timestamp"], errors="raise", utc=True
    ).dt.tz_convert(TIMEZONE)

    cfg = config or HostelSimulationConfig()
    sim_df = simulate_multiregion_hostel_demand(weather_df, base_config=cfg)
    validate_simulated_demand(sim_df, expected_records=weather_meta["records"])

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    sim_df.to_csv(MULTILOCATION_SIMULATION_FILE, index=False)
    sim_sha = hashlib.sha256(
        MULTILOCATION_SIMULATION_FILE.read_bytes()
    ).hexdigest()

    per_location_stats = {
        str(loc_id): {
            "facility_id": str(grp["facility_id"].iloc[0]),
            "seed": cfg.random_seed + LOCATION_REGISTRY[str(loc_id)].seed_offset,
            "heating_scale": LOCATION_REGISTRY[str(loc_id)].heating_scale,
            "cooling_scale": LOCATION_REGISTRY[str(loc_id)].cooling_scale,
            "occupancy_scale": LOCATION_REGISTRY[str(loc_id)].occupancy_scale,
            "records": len(grp),
            **_summarize_demand(grp),
        }
        for loc_id, grp in sim_df.groupby("location_id", sort=False)
    }

    metadata = {
        "dataset_name": "FrostGrid Multi-Region Synthetic Hostel Demand 2023-2025",
        "data_type": "synthetic_multiregion_electricity_demand",
        "is_synthetic": True,
        "notice": (
            f"{SIMULATION_DATA_NOTICE} Regional scaling assumptions are synthetic "
            "and do not represent verified metered electricity consumption."
        ),
        "source_weather_dataset": weather_meta["dataset_name"],
        "source_weather_sha256": weather_meta["processed_sha256"],
        "dataset_sha256": sim_sha,
        "locations": list(per_location_stats.keys()),
        "location_count": len(per_location_stats),
        "records": len(sim_df),
        "feature_count": len(sim_df.columns),
        "columns": list(sim_df.columns),
        "base_random_seed": cfg.random_seed,
        "simulation_parameters": asdict(cfg),
        "per_location_statistics": per_location_stats,
        "summary_statistics": _summarize_demand(sim_df),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "validation_status": "passed",
    }

    MULTILOCATION_SIMULATION_METADATA_FILE.write_text(
        json.dumps(metadata, indent=4), encoding="utf-8"
    )
    return sim_df, metadata


def main() -> None:
    """CLI entry point for historical hostel demand generation."""
    sim_df, metadata = generate_historical_simulation()
    stats = metadata["summary_statistics"]

    print("=" * 60)
    print("FROSTGRID SYNTHETIC HOSTEL SIMULATION SUMMARY")
    print("=" * 60)
    print(f"Notice: {metadata['notice']}")
    print(f"Records: {len(sim_df):,}")
    print(f"Random seed: {metadata['random_seed']}")
    print(f"Dataset SHA-256: {metadata['dataset_sha256']}")
    print(
        f"Baseline kW: min={stats['baseline_kw_min']}, "
        f"mean={stats['baseline_kw_mean']}, max={stats['baseline_kw_max']}"
    )
    print(
        f"Flexible kW: mean={stats['flexible_kw_mean']}, max={stats['flexible_kw_max']}"
    )
    print(
        f"Total kW:    min={stats['total_kw_min']}, "
        f"mean={stats['total_kw_mean']}, max={stats['total_kw_max']}"
    )
    print(f"Baseline overload hours (> {metadata['simulation_parameters']['capacity_kw']} kW): "
          f"{stats['baseline_overload_hours']}")
    print(f"Total overload hours    (> {metadata['simulation_parameters']['capacity_kw']} kW): "
          f"{stats['total_overload_hours']}")
    print(f"Saved dataset:  {HOSTEL_SIMULATION_FILE}")
    print(f"Saved metadata: {HOSTEL_SIMULATION_METADATA_FILE}")
    print("=" * 60)

    if MULTILOCATION_PROCESSED_FILE.exists():
        m_df, m_meta = generate_multiregion_simulation()
        print(
            f"\nMulti-region simulation complete: {m_meta['location_count']} cities, "
            f"{len(m_df):,} total records (SHA-256: {m_meta['dataset_sha256'][:16]}...)"
        )
        for loc_id, lstats in m_meta["per_location_statistics"].items():
            print(
                f"  {loc_id:12s} | baseline mean={lstats['baseline_kw_mean']:5.2f}, "
                f"max={lstats['baseline_kw_max']:6.2f} | "
                f"base_overload_hrs={lstats['baseline_overload_hours']:4d}, "
                f"total_overload_hrs={lstats['total_overload_hours']:4d}"
            )


if __name__ == "__main__":
    main()
