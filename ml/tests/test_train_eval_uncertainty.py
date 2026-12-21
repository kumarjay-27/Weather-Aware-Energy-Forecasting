"""Automated tests for chronological splitting, model artifacts, evaluation, and uncertainty."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.config import HORIZON_HOURS
from ml.evaluate import (
    EVALUATION_REPORT_PATH,
    PLOTS_DIR,
    compute_forecast_metrics,
    safe_wape,
)
from ml.features import FEATURE_COLUMNS
from ml.train import (
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    compute_chronological_splits,
)
from ml.uncertainty import (
    CALIBRATION_ARTIFACT_PATH,
    calibrate_one_sided_margin,
    compute_available_capacity,
    compute_safe_baseline,
    empirical_upper_coverage,
    load_uncertainty_calibration,
)


def test_chronological_splits_strict_ordering() -> None:
    """Verify 70/15/15 split boundaries are strictly chronological and non-overlapping."""
    splits = compute_chronological_splits(26304)
    assert splits.train_end == int(26304 * 0.70)
    assert splits.train_end < splits.val_select_end < splits.val_end < splits.total_rows

    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_chronological_splits(1000, train_ratio=0.5, validation_ratio=0.2, test_ratio=0.2)


def test_saved_model_and_metadata_artifacts() -> None:
    """Verify trained RF model artifact loads cleanly and preserves feature ordering."""
    assert MODEL_ARTIFACT_PATH.exists()
    assert MODEL_METADATA_PATH.exists()

    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert tuple(meta["feature_columns"]) == FEATURE_COLUMNS
    assert meta["artifact_size_bytes"] == MODEL_ARTIFACT_PATH.stat().st_size
    assert meta["dataset_provenance"]["is_synthetic"] is True

    model = joblib.load(MODEL_ARTIFACT_PATH)
    sample_x = pd.DataFrame(
        np.zeros((1, len(FEATURE_COLUMNS)), dtype=float),
        columns=list(FEATURE_COLUMNS),
    )
    pred = model.predict(sample_x)
    assert pred.shape == (1,)
    assert np.isfinite(pred[0])


def test_uncertainty_calibration_and_capacity_math(tmp_path: Path) -> None:
    """Verify one-sided quantile calibration, negative capacity retention, and missing-file guard."""
    actual = np.array([10.0, 12.0, 14.0, 16.0, 20.0])
    predicted = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    # Residuals = [0, 1, 2, 3, 6]
    margin = calibrate_one_sided_margin(actual, predicted, quantile=0.95)
    assert margin > 0.0
    cov = empirical_upper_coverage(actual, predicted, margin)
    assert cov >= 0.8

    safe = compute_safe_baseline(55.0, 8.0)
    assert np.isclose(safe, 63.0)

    # Available capacity must NOT clip negative overload values to zero
    avail = compute_available_capacity(capacity_kw=60.0, safe_baseline_kw=safe)
    assert np.isclose(avail, -3.0)

    # Missing calibration file must raise FileNotFoundError (never return 0)
    with pytest.raises(FileNotFoundError):
        load_uncertainty_calibration(tmp_path / "missing_calibration.json")

    # Malformed calibration payloads must raise errors
    bad_dict = tmp_path / "bad_dict.json"
    bad_dict.write_text(json.dumps({"margins_kw": "invalid"}), encoding="utf-8")
    with pytest.raises(TypeError, match="margins_kw"):
        load_uncertainty_calibration(bad_dict)

    missing_key = tmp_path / "missing_key.json"
    missing_key.write_text(json.dumps({"margins_kw": {"ml": 2.5}}), encoding="utf-8")
    with pytest.raises(ValueError, match="seasonal_naive"):
        load_uncertainty_calibration(missing_key)

    neg_margin = tmp_path / "neg_margin.json"
    neg_margin.write_text(
        json.dumps({"margins_kw": {"ml": -1.0, "seasonal_naive": 4.0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid calibrated margin"):
        load_uncertainty_calibration(neg_margin)

    with pytest.raises(ValueError, match="quantile"):
        calibrate_one_sided_margin(actual, predicted, quantile=1.0)
    with pytest.raises(ValueError, match="finite"):
        calibrate_one_sided_margin(np.array([np.nan, 1.0]), np.array([1.0, 1.0]))


def test_saved_calibration_and_evaluation_artifacts() -> None:
    """Verify calibration and evaluation artifacts exist with separate ML and Naive margins."""
    calib = load_uncertainty_calibration(CALIBRATION_ARTIFACT_PATH)
    assert calib["margins_kw"]["ml"] > 0.0
    assert calib["margins_kw"]["seasonal_naive"] > 0.0

    assert EVALUATION_REPORT_PATH.exists()
    report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["conditional_on_perfect_weather_information"] is True
    assert report["test_period"]["total_slot_predictions"] >= HORIZON_HOURS
    assert len(report["weather_forecast_sensitivity"]) == 4

    for plot_rel in report["plots"]:
        assert (PLOTS_DIR.parents[2] / plot_rel).exists()


def test_evaluation_metrics_and_zero_denominator_guard() -> None:
    """Verify safe_wape and compute_forecast_metrics calculations."""
    assert safe_wape(np.zeros(4), np.ones(4)) is None

    actual = np.array([10.0, 20.0, 30.0, 40.0])
    pred = np.array([12.0, 18.0, 30.0, 36.0])
    months = np.array([1, 1, 7, 7])
    metrics = compute_forecast_metrics(actual, pred, months, uncertainty_kw=4.0)

    # Abs errors = [2, 2, 0, 4] -> MAE = 2.0
    assert np.isclose(metrics["mae_kw"], 2.0)
    assert np.isclose(metrics["winter_mae_kw"], 2.0)
    assert np.isclose(metrics["wape"], 8.0 / 100.0)
    assert metrics["empirical_uncertainty_coverage"] == 1.0
