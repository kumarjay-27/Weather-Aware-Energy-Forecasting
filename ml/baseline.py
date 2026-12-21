"""Seasonal Naive baseline forecaster (24-hour previous-day benchmark and fallback)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import HORIZON_HOURS, SEASONAL_PERIOD_HOURS, TIMEZONE


def forecast_seasonal_naive(
    recent_observations: pd.DataFrame | list[dict],
    forecast_start: pd.Timestamp | str,
    horizon_hours: int = HORIZON_HOURS,
    timezone: str = TIMEZONE,
) -> np.ndarray:
    """Produce a 24-hour forecast using same-hour demand from 24 hours earlier.

    Rule:
        ``prediction(t) = actual_baseline(t - 24 hours)``

    Requires at least 24 complete, contiguous, non-negative hourly observations
    immediately preceding ``forecast_start``. Explicitly prevents access to
    future observations at or after ``forecast_start``.

    Args:
        recent_observations: DataFrame or list of dicts with ``timestamp`` and
            ``actual_baseline_kw``.
        forecast_start: Start timestamp of the forecast horizon (timezone-aware).
        horizon_hours: Forecast horizon length (must be <= 24 for single-day lag,
            or wraps modulo 24h seasonal cycle if > 24).
        timezone: Target timezone for timestamp alignment.

    Returns:
        1D NumPy array of length ``horizon_hours`` with baseline predictions in kW.
    """
    if horizon_hours <= 0:
        raise ValueError("horizon_hours must be positive")
    if horizon_hours > SEASONAL_PERIOD_HOURS:
        raise ValueError(
            f"Seasonal Naive requires horizon_hours <= {SEASONAL_PERIOD_HOURS} "
            f"to avoid multi-day lookahead leakage, got {horizon_hours}"
        )

    start_ts = pd.Timestamp(forecast_start)
    if start_ts.tzinfo is None:
        raise ValueError("forecast_start must be timezone-aware")
    start_ts = start_ts.tz_convert(timezone)

    df = (
        recent_observations.copy()
        if isinstance(recent_observations, pd.DataFrame)
        else pd.DataFrame(recent_observations)
    )
    if df.empty or not {"timestamp", "actual_baseline_kw"}.issubset(df.columns):
        raise ValueError(
            "recent_observations must contain 'timestamp' and 'actual_baseline_kw'"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="raise", utc=True
    ).dt.tz_convert(timezone)
    df["actual_baseline_kw"] = pd.to_numeric(
        df["actual_baseline_kw"], errors="raise"
    ).astype(float)

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in recent_observations")
    if df["actual_baseline_kw"].isna().any():
        raise ValueError("Missing values in recent_observations")
    if not np.isfinite(df["actual_baseline_kw"].to_numpy()).all():
        raise ValueError("Non-finite demand values in recent_observations")
    if (df["actual_baseline_kw"] < 0).any():
        raise ValueError("Negative demand values in recent_observations")

    # Enforce strict exclusion of future observations (>= forecast_start)
    if (df["timestamp"] >= start_ts).any():
        raise ValueError(
            "Future observations at or after forecast_start are not permitted"
        )

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Require complete preceding 24 hourly timestamps [start - 24h .. start - 1h]
    expected_window = pd.date_range(
        start=start_ts - pd.Timedelta(hours=SEASONAL_PERIOD_HOURS),
        end=start_ts - pd.Timedelta(hours=1),
        freq="h",
    )

    lookup = df.set_index("timestamp")["actual_baseline_kw"]
    missing_ts = [ts for ts in expected_window if ts not in lookup.index]
    if missing_ts:
        raise ValueError(
            f"Insufficient or non-contiguous history: missing {len(missing_ts)} "
            f"of required {SEASONAL_PERIOD_HOURS} preceding hourly observations"
        )

    target_lag_times = [
        start_ts + pd.Timedelta(hours=h) - pd.Timedelta(hours=SEASONAL_PERIOD_HOURS)
        for h in range(horizon_hours)
    ]
    preds = np.array([float(lookup.loc[ts]) for ts in target_lag_times], dtype=float)
    return preds


def seasonal_naive_batch(
    baseline_series: np.ndarray,
    origin_indices: np.ndarray,
    horizon_hours: int = HORIZON_HOURS,
) -> np.ndarray:
    """Vectorised Seasonal Naive 24-hour predictions for evaluation origins.

    For each origin ``t0`` and step ``h in 0..horizon_hours-1``, predicts
    ``baseline_series[t0 + h - 24]``.
    """
    origins = np.asarray(origin_indices, dtype=int)
    if len(origins) == 0:
        return np.empty((0, horizon_hours), dtype=float)
    if horizon_hours > SEASONAL_PERIOD_HOURS:
        raise ValueError("horizon_hours must be <= 24")
    if (origins < SEASONAL_PERIOD_HOURS).any():
        raise ValueError("Origins must have at least 24 hours of prior history")
    if (origins + horizon_hours > len(baseline_series)).any():
        raise ValueError("Origins exceed series length")

    preds = np.zeros((len(origins), horizon_hours), dtype=float)
    for step in range(horizon_hours):
        preds[:, step] = baseline_series[origins + step - SEASONAL_PERIOD_HOURS]
    return preds
