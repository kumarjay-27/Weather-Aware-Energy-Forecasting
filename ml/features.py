"""Leakage-safe feature engineering and recursive 24-hour forecasting helpers."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from ml.config import (
    COOLING_BALANCE_TEMP_C,
    HEATING_BALANCE_TEMP_C,
    HISTORY_HOURS,
    HORIZON_HOURS,
    LAG_HOURS,
    ROLLING_WINDOWS,
    TIMEZONE,
)

WEATHER_FEATURE_COLUMNS: tuple[str, ...] = (
    "temperature_c",
    "humidity_pct",
    "heating_degree",
    "cooling_degree",
)

CALENDAR_FEATURE_COLUMNS: tuple[str, ...] = (
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
)

LAG_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"demand_lag_{lag}" for lag in LAG_HOURS
)

ROLLING_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    col
    for window in ROLLING_WINDOWS
    for col in (f"demand_roll_mean_{window}", f"demand_roll_std_{window}")
)

GEOGRAPHIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "elevation_m",
)

FEATURE_COLUMNS: tuple[str, ...] = (
    WEATHER_FEATURE_COLUMNS
    + CALENDAR_FEATURE_COLUMNS
    + LAG_FEATURE_COLUMNS
    + ROLLING_FEATURE_COLUMNS
)

MULTIREGION_FEATURE_COLUMNS: tuple[str, ...] = (
    FEATURE_COLUMNS + GEOGRAPHIC_FEATURE_COLUMNS
)

DEFAULT_HUMIDITY_PCT = 50.0


class Predictor(Protocol):
    """Protocol for regression estimators supporting scikit-learn predict."""

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict baseline demand values for feature rows."""


def build_weather_calendar_features(
    weather_df: pd.DataFrame,
    timezone: str = TIMEZONE,
) -> pd.DataFrame:
    """Compute deterministic weather and calendar features without touching target values.

    Args:
        weather_df: DataFrame with ``timestamp``, ``temperature_c``, and optional
            ``humidity_pct``.
        timezone: Target timezone for calendar feature extraction.

    Returns:
        DataFrame with timestamp and all weather/calendar columns in canonical order.
    """
    if "timestamp" not in weather_df.columns or "temperature_c" not in weather_df.columns:
        raise ValueError("weather_df must contain 'timestamp' and 'temperature_c'")

    df = weather_df.copy()
    ts = pd.to_datetime(df["timestamp"], errors="raise", utc=True).dt.tz_convert(
        timezone
    )
    df["timestamp"] = ts

    temp = pd.to_numeric(df["temperature_c"], errors="raise").astype(float)
    if not np.isfinite(temp.to_numpy()).all():
        raise ValueError("Non-finite temperature_c values detected")
    df["temperature_c"] = temp

    if "humidity_pct" in df.columns:
        hum = pd.to_numeric(df["humidity_pct"], errors="coerce").astype(float)
        hum = hum.fillna(DEFAULT_HUMIDITY_PCT)
    else:
        hum = pd.Series(DEFAULT_HUMIDITY_PCT, index=df.index, dtype=float)
    if not np.isfinite(hum.to_numpy()).all():
        raise ValueError("Non-finite humidity_pct values detected")
    df["humidity_pct"] = hum

    df["heating_degree"] = np.maximum(0.0, HEATING_BALANCE_TEMP_C - df["temperature_c"])
    df["cooling_degree"] = np.maximum(0.0, df["temperature_c"] - COOLING_BALANCE_TEMP_C)

    dt = df["timestamp"].dt
    df["hour"] = dt.hour.astype(int)
    df["day_of_week"] = dt.day_of_week.astype(int)
    df["month"] = dt.month.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    cyclical_specs = (
        ("hour", "hour", 24, 0),
        ("day_of_week", "weekday", 7, 0),
        ("month", "month", 12, 1),
    )
    for col, prefix, period, offset in cyclical_specs:
        angle = 2.0 * np.pi * (df[col] - offset) / period
        df[f"{prefix}_sin"] = np.sin(angle)
        df[f"{prefix}_cos"] = np.cos(angle)

    return df


def build_training_features(
    df: pd.DataFrame,
    target_col: str = "actual_baseline_kw",
    extra_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build leakage-free supervised training matrix (X, y, timestamps).

    Lag and rolling statistics at row ``t`` strictly use ``target_col`` at
    ``t - 1`` and earlier (via ``shift(1)``). Rows lacking full 168-hour
    history are dropped.

    Args:
        df: Chronological hourly DataFrame containing weather and target demand.
        target_col: Name of non-controllable baseline demand column.
        extra_columns: Optional static/geographic feature columns to preserve.

    Returns:
        Tuple of ``(X, y, timestamps)`` with identical row indexing.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' missing from DataFrame")
    if "humidity_pct" in df.columns and df["humidity_pct"].isna().any():
        raise ValueError("Training dataframe contains missing humidity_pct values")

    work = build_weather_calendar_features(df)
    if not work["timestamp"].is_monotonic_increasing:
        raise ValueError("Training dataframe timestamps must be monotonically increasing")
    if work["timestamp"].duplicated().any():
        raise ValueError("Training dataframe contains duplicate timestamps")

    diffs = work["timestamp"].diff().dropna()
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("Training dataframe must have contiguous hourly timestamps")

    demand = pd.to_numeric(df[target_col], errors="raise").astype(float)
    if not np.isfinite(demand.to_numpy()).all() or (demand < 0).any():
        raise ValueError("Target demand contains invalid or negative values")

    # Strict shift(1) ensures zero access to target at t or t+k
    shifted = demand.shift(1)
    for lag in LAG_HOURS:
        work[f"demand_lag_{lag}"] = demand.shift(lag)

    for window in ROLLING_WINDOWS:
        roller = shifted.rolling(window=window, min_periods=window)
        work[f"demand_roll_mean_{window}"] = roller.mean()
        work[f"demand_roll_std_{window}"] = roller.std(ddof=0)

    out_cols = list(FEATURE_COLUMNS) + list(extra_columns)
    for col in extra_columns:
        if col not in work.columns:
            raise ValueError(f"Missing required feature column '{col}'")

    valid_mask = work[out_cols].notna().all(axis=1)
    x = work.loc[valid_mask, out_cols].reset_index(drop=True)
    y = demand.loc[valid_mask].reset_index(drop=True)
    timestamps = work.loc[valid_mask, "timestamp"].reset_index(drop=True)

    return x, y, timestamps


def build_multiregion_training_features(
    df: pd.DataFrame,
    group_col: str = "location_id",
    target_col: str = "actual_baseline_kw",
    feature_columns: tuple[str, ...] = MULTIREGION_FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Build grouped supervised features with strict cross-location isolation.

    Computes lags and rolling windows independently per ``group_col`` so no
    target history can leak across different facilities or cities.
    """
    if group_col not in df.columns:
        raise ValueError(f"Grouping column '{group_col}' missing from DataFrame")

    extra_cols = tuple(
        col for col in feature_columns if col not in FEATURE_COLUMNS
    )

    x_parts: list[pd.DataFrame] = []
    y_parts: list[pd.Series] = []
    ts_parts: list[pd.Series] = []
    grp_parts: list[pd.Series] = []

    for group_val, grp_df in df.groupby(group_col, sort=False):
        ordered = grp_df.sort_values("timestamp").reset_index(drop=True)
        x_g, y_g, ts_g = build_training_features(
            ordered,
            target_col=target_col,
            extra_columns=extra_cols,
        )
        x_parts.append(x_g[list(feature_columns)])
        y_parts.append(y_g)
        ts_parts.append(ts_g)
        grp_parts.append(pd.Series([str(group_val)] * len(x_g), name=group_col))

    x_all = pd.concat(x_parts, ignore_index=True)
    y_all = pd.concat(y_parts, ignore_index=True)
    ts_all = pd.concat(ts_parts, ignore_index=True)
    grp_all = pd.concat(grp_parts, ignore_index=True)
    return x_all, y_all, ts_all, grp_all


def _compute_step_demand_features(history: np.ndarray) -> dict[str, float]:
    """Compute lag and rolling features for the next slot from a history array."""
    if len(history) < HISTORY_HOURS:
        raise ValueError(
            f"Need at least {HISTORY_HOURS} historical observations, got {len(history)}"
        )

    feats: dict[str, float] = {}
    for lag in LAG_HOURS:
        feats[f"demand_lag_{lag}"] = float(history[-lag])

    for window in ROLLING_WINDOWS:
        tail = history[-window:]
        feats[f"demand_roll_mean_{window}"] = float(np.mean(tail))
        feats[f"demand_roll_std_{window}"] = float(np.std(tail, ddof=0))

    return feats


def recursive_forecast_horizon(
    model: Predictor,
    history_baseline_kw: np.ndarray | list[float],
    future_weather_df: pd.DataFrame,
    horizon_hours: int = HORIZON_HOURS,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    location_metadata: dict[str, float] | None = None,
) -> np.ndarray:
    """Generate a recursive multi-step forecast using prior predictions for later slots.

    Args:
        model: Fitted regression model with ``.predict()``.
        history_baseline_kw: Chronological array of at least ``HISTORY_HOURS``
            preceding observed baseline demand values (ending at ``t_0 - 1h``).
        future_weather_df: Contiguous weather forecast dataframe of length ``horizon_hours``.
        horizon_hours: Forecast horizon length (default 24).
        feature_columns: Exact ordered tuple of feature names expected by ``model``.
        location_metadata: Optional geographic dictionary (latitude, longitude, elevation_m).

    Returns:
        1D NumPy array of length ``horizon_hours`` with non-negative predictions.
    """
    hist = np.asarray(history_baseline_kw, dtype=float)
    if len(hist) < HISTORY_HOURS:
        raise ValueError(
            f"ML recursive forecast requires {HISTORY_HOURS} history observations, got {len(hist)}"
        )
    if not np.isfinite(hist).all() or (hist < 0).any():
        raise ValueError("Historical baseline observations contain invalid or negative values")
    if len(future_weather_df) != horizon_hours:
        raise ValueError(
            f"Expected {horizon_hours} future weather rows, got {len(future_weather_df)}"
        )

    wx = build_weather_calendar_features(future_weather_df).reset_index(drop=True)
    if location_metadata:
        for geo_col in GEOGRAPHIC_FEATURE_COLUMNS:
            if geo_col in location_metadata and geo_col not in wx.columns:
                wx[geo_col] = float(location_metadata[geo_col])

    buffer = list(hist[-HISTORY_HOURS:])
    preds = np.zeros(horizon_hours, dtype=float)

    static_cols = [
        col
        for col in WEATHER_FEATURE_COLUMNS + CALENDAR_FEATURE_COLUMNS + GEOGRAPHIC_FEATURE_COLUMNS
        if col in feature_columns
    ]

    for step in range(horizon_hours):
        row = {col: float(wx.loc[step, col]) for col in static_cols}
        row.update(_compute_step_demand_features(np.asarray(buffer, dtype=float)))
        x_step = pd.DataFrame([[row[col] for col in feature_columns]], columns=list(feature_columns))
        y_hat = max(0.0, float(model.predict(x_step)[0]))
        preds[step] = y_hat
        buffer.append(y_hat)

    return preds


def recursive_forecast_batch(
    model: Predictor,
    weather_calendar_df: pd.DataFrame,
    baseline_series: np.ndarray,
    origin_indices: np.ndarray,
    horizon_hours: int = HORIZON_HOURS,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> np.ndarray:
    """Vectorised recursive 24-hour forecasts across multiple historical origins.

    Mathematically identical to calling ``recursive_forecast_horizon`` per origin,
    batched by horizon step so evaluation over thousands of origins executes quickly.

    Args:
        model: Fitted regression model.
        weather_calendar_df: Precomputed weather+calendar DataFrame aligned with
            ``baseline_series``.
        baseline_series: Full 1D array of actual baseline demand.
        origin_indices: 1D integer array of forecast start indices ``t_0``. Each
            origin uses ``baseline_series[t_0 - HISTORY_HOURS : t_0]`` and predicts
            indices ``t_0 .. t_0 + horizon_hours - 1``.
        horizon_hours: Number of forecast steps (default 24).
        feature_columns: Ordered feature columns matching model training.

    Returns:
        2D array of shape ``(len(origin_indices), horizon_hours)``.
    """
    origins = np.asarray(origin_indices, dtype=int)
    n_origins = len(origins)
    if n_origins == 0:
        return np.empty((0, horizon_hours), dtype=float)

    if (origins < HISTORY_HOURS).any():
        raise ValueError("All forecast origins must have at least 168 preceding hours")
    if (origins + horizon_hours > len(baseline_series)).any():
        raise ValueError("Forecast origins exceed available horizon length")

    # History matrix of shape (n_origins, HISTORY_HOURS + horizon_hours)
    history_mat = np.zeros((n_origins, HISTORY_HOURS + horizon_hours), dtype=float)
    for i, t0 in enumerate(origins):
        history_mat[i, :HISTORY_HOURS] = baseline_series[t0 - HISTORY_HOURS : t0]

    wx_cols = [
        col
        for col in WEATHER_FEATURE_COLUMNS + CALENDAR_FEATURE_COLUMNS + GEOGRAPHIC_FEATURE_COLUMNS
        if col in feature_columns
    ]
    wx_values = weather_calendar_df[wx_cols].to_numpy(dtype=float)

    preds = np.zeros((n_origins, horizon_hours), dtype=float)

    for step in range(horizon_hours):
        end_pos = HISTORY_HOURS + step
        target_indices = origins + step

        step_dict: dict[str, np.ndarray] = {}
        for col_idx, col_name in enumerate(wx_cols):
            step_dict[col_name] = wx_values[target_indices, col_idx]

        for lag in LAG_HOURS:
            step_dict[f"demand_lag_{lag}"] = history_mat[:, end_pos - lag]

        for window in ROLLING_WINDOWS:
            window_slice = history_mat[:, end_pos - window : end_pos]
            step_dict[f"demand_roll_mean_{window}"] = np.mean(window_slice, axis=1)
            step_dict[f"demand_roll_std_{window}"] = np.std(window_slice, axis=1, ddof=0)

        x_step = pd.DataFrame(
            {col: step_dict[col] for col in feature_columns},
            columns=list(feature_columns),
        )
        step_pred = np.maximum(0.0, model.predict(x_step))
        preds[:, step] = step_pred
        history_mat[:, end_pos] = step_pred

    return preds
