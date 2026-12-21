"""Automated tests for leakage-safe feature engineering and Seasonal Naive baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.baseline import forecast_seasonal_naive, seasonal_naive_batch
from ml.config import HISTORY_HOURS, HORIZON_HOURS, TIMEZONE
from ml.features import (
    FEATURE_COLUMNS,
    build_training_features,
    build_weather_calendar_features,
    recursive_forecast_batch,
    recursive_forecast_horizon,
)


class _DummyLinearModel:
    """Deterministic model whose prediction depends on lag_1 and heating_degree."""

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x, columns=list(FEATURE_COLUMNS))
        return 0.5 * df["demand_lag_1"].to_numpy() + 1.2 * df["heating_degree"].to_numpy() + 5.0


def _synthetic_hourly_frame(n_hours: int = 240) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01 00:00:00", periods=n_hours, freq="h", tz=TIMEZONE)
    hours = np.arange(n_hours)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_c": 12.0 + 6.0 * np.sin(2 * np.pi * hours / 24.0),
            "humidity_pct": 60.0 + 10.0 * np.cos(2 * np.pi * hours / 24.0),
            "actual_baseline_kw": 20.0 + 5.0 * np.sin(2 * np.pi * hours / 24.0) + 0.01 * hours,
        }
    )


def test_no_target_leakage_in_training_features() -> None:
    """Perturbing y at index t and future indices must not alter X at row t."""
    df = _synthetic_hourly_frame(240)
    x_orig, y_orig, ts_orig = build_training_features(df)
    assert len(x_orig) == 240 - HISTORY_HOURS
    assert list(x_orig.columns) == list(FEATURE_COLUMNS)

    # Corrupt target values from row 180 onwards (corresponding to X row 12 onwards)
    df_perturbed = df.copy()
    df_perturbed.loc[180:, "actual_baseline_kw"] = 999.0
    x_pert, _, _ = build_training_features(df_perturbed)

    # At row idx 12 (timestamp index 180), features must be 100% identical to original!
    pd.testing.assert_series_equal(x_orig.iloc[12], x_pert.iloc[12])
    # And rolling mean 3 at row 0 (timestamp index 168) must equal mean of indices 165, 166, 167
    expected_roll3 = float(df["actual_baseline_kw"].iloc[165:168].mean())
    assert np.isclose(x_orig.loc[0, "demand_roll_mean_3"], expected_roll3)
    assert len(y_orig) == len(ts_orig)


def test_recursive_forecast_uses_own_predictions_and_matches_batch() -> None:
    """Verify recursive step-by-step forecast matches batch forecast and uses prior predictions."""
    df = _synthetic_hourly_frame(240)
    wx_cal = build_weather_calendar_features(df)
    baseline = df["actual_baseline_kw"].to_numpy(dtype=float)

    origin = 192
    model = _DummyLinearModel()

    single_preds = recursive_forecast_horizon(
        model=model,
        history_baseline_kw=baseline[origin - HISTORY_HOURS : origin],
        future_weather_df=df.iloc[origin : origin + HORIZON_HOURS][
            ["timestamp", "temperature_c", "humidity_pct"]
        ],
    )

    batch_preds = recursive_forecast_batch(
        model=model,
        weather_calendar_df=wx_cal,
        baseline_series=baseline,
        origin_indices=np.array([origin]),
    )

    assert single_preds.shape == (HORIZON_HOURS,)
    assert np.allclose(single_preds, batch_preds[0], atol=1e-12)

    # Confirm step 1 uses step 0 prediction (not actual_baseline_kw[origin])
    step1_temp = float(df.loc[origin + 1, "temperature_c"])
    step1_hdd = max(0.0, 18.0 - step1_temp)
    expected_step1 = 0.5 * single_preds[0] + 1.2 * step1_hdd + 5.0
    assert np.isclose(single_preds[1], expected_step1)


def test_seasonal_naive_correctness_and_batch_equivalence() -> None:
    """Verify Seasonal Naive returns exact t - 24h baseline values."""
    df = _synthetic_hourly_frame(72)
    origin = 48
    forecast_start = df.loc[origin, "timestamp"]

    preds = forecast_seasonal_naive(
        recent_observations=df.iloc[:origin][["timestamp", "actual_baseline_kw"]],
        forecast_start=forecast_start,
        horizon_hours=HORIZON_HOURS,
    )
    expected = df.iloc[origin - 24 : origin]["actual_baseline_kw"].to_numpy()
    assert np.allclose(preds, expected)

    batch = seasonal_naive_batch(
        baseline_series=df["actual_baseline_kw"].to_numpy(),
        origin_indices=np.array([origin]),
        horizon_hours=HORIZON_HOURS,
    )
    assert np.allclose(preds, batch[0])


def test_seasonal_naive_rejects_invalid_or_insufficient_history() -> None:
    """Verify explicit errors on insufficient history, gaps, future leakage, and negatives."""
    df = _synthetic_hourly_frame(48)
    forecast_start = df.loc[30, "timestamp"]

    # Fewer than 24 preceding hours
    with pytest.raises(ValueError, match="Insufficient"):
        forecast_seasonal_naive(
            recent_observations=df.iloc[10:30][["timestamp", "actual_baseline_kw"]],
            forecast_start=forecast_start,
        )

    # Gap inside preceding 24 hours
    gapped = df.iloc[6:30][["timestamp", "actual_baseline_kw"]].drop(index=15)
    with pytest.raises(ValueError, match="missing 1"):
        forecast_seasonal_naive(recent_observations=gapped, forecast_start=forecast_start)

    # Future observation leakage (>= forecast_start)
    with pytest.raises(ValueError, match="Future observations"):
        forecast_seasonal_naive(
            recent_observations=df.iloc[6:32][["timestamp", "actual_baseline_kw"]],
            forecast_start=forecast_start,
        )

    # Negative demand
    neg = df.iloc[6:30][["timestamp", "actual_baseline_kw"]].copy()
    neg.iloc[0, neg.columns.get_loc("actual_baseline_kw")] = -1.0
    with pytest.raises(ValueError, match="Negative"):
        forecast_seasonal_naive(recent_observations=neg, forecast_start=forecast_start)

    # Invalid horizon or naive timestamp
    with pytest.raises(ValueError, match="horizon_hours"):
        forecast_seasonal_naive(
            recent_observations=df.iloc[6:30][["timestamp", "actual_baseline_kw"]],
            forecast_start=forecast_start,
            horizon_hours=25,
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        forecast_seasonal_naive(
            recent_observations=df.iloc[6:30][["timestamp", "actual_baseline_kw"]],
            forecast_start="2025-01-02 06:00:00",
        )


def test_training_features_rejects_missing_humidity_or_negative_target() -> None:
    """Verify training feature builder guards missing humidity and negative targets."""
    df = _synthetic_hourly_frame(200)
    bad_hum = df.copy()
    bad_hum.loc[5, "humidity_pct"] = np.nan
    with pytest.raises(ValueError, match="missing humidity_pct"):
        build_training_features(bad_hum)

    bad_neg = df.copy()
    bad_neg.loc[5, "actual_baseline_kw"] = -2.0
    with pytest.raises(ValueError, match="negative"):
        build_training_features(bad_neg)
