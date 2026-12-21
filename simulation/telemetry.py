"""Telemetry stream formatting and validation helpers for FrostGrid simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.config import FACILITY_CAPACITY_KW, FACILITY_ID


def dataframe_to_telemetry_records(
    df: pd.DataFrame,
    facility_id: str = FACILITY_ID,
    capacity_kw: float = FACILITY_CAPACITY_KW,
) -> list[dict[str, Any]]:
    """Convert a simulated hostel dataframe into structured telemetry events.

    Args:
        df: Simulated dataframe containing timestamp, actual_baseline_kw,
            actual_flexible_kw, and actual_total_kw.
        facility_id: Facility identifier string.
        capacity_kw: Contracted facility capacity in kW.

    Returns:
        List of JSON-serialisable telemetry dictionaries.
    """
    required = {
        "timestamp",
        "actual_baseline_kw",
        "actual_flexible_kw",
        "actual_total_kw",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required telemetry columns: {sorted(missing)}")

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        baseline = float(row["actual_baseline_kw"])
        flexible = float(row["actual_flexible_kw"])
        total = float(row["actual_total_kw"])

        if baseline < 0 or flexible < 0 or total < 0:
            raise ValueError("Telemetry demand values must be non-negative")
        if not np.isclose(total, baseline + flexible, atol=1e-3):
            raise ValueError("Telemetry total_kw does not equal baseline + flexible")

        ts = row["timestamp"]
        ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)

        records.append(
            {
                "facility_id": str(row.get("facility_id", facility_id)),
                "timestamp": ts_str,
                "actual_baseline_kw": round(baseline, 3),
                "actual_flexible_kw": round(flexible, 3),
                "actual_total_kw": round(total, 3),
                "capacity_kw": float(row.get("capacity_kw", capacity_kw)),
                "is_overloaded": bool(total > float(row.get("capacity_kw", capacity_kw))),
                "is_synthetic": True,
            }
        )

    return records


def extract_forecast_observations(
    telemetry_records: list[dict[str, Any]],
    lookback_hours: int,
) -> list[dict[str, Any]]:
    """Slice the trailing ``lookback_hours`` baseline observations for forecast API input."""
    if lookback_hours <= 0:
        raise ValueError("lookback_hours must be positive")
    if len(telemetry_records) < lookback_hours:
        raise ValueError(
            f"Need {lookback_hours} telemetry records, got {len(telemetry_records)}"
        )

    return [
        {
            "timestamp": rec["timestamp"],
            "actual_baseline_kw": rec["actual_baseline_kw"],
        }
        for rec in telemetry_records[-lookback_hours:]
    ]
