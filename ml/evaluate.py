"""Rolling 24-hour model evaluation, weather sensitivity, and diagnostic plots."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.baseline import seasonal_naive_batch
from ml.config import (
    ARTIFACT_DIR,
    FACILITY_CAPACITY_KW,
    HORIZON_HOURS,
    MODEL_VERSION,
    RANDOM_SEED,
)
from ml.features import (
    FEATURE_COLUMNS,
    MULTIREGION_FEATURE_COLUMNS,
    build_weather_calendar_features,
    recursive_forecast_batch,
)
from ml.train import (
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    MULTIREGION_MODEL_ARTIFACT_PATH,
    MULTIREGION_MODEL_METADATA_PATH,
    compute_chronological_splits,
    load_verified_multiregion_data,
    load_verified_simulation_data,
    train_multiregion_model,
)
from ml.uncertainty import (
    CALIBRATION_ARTIFACT_PATH,
    MULTIREGION_CALIBRATION_ARTIFACT_PATH,
    calibrate_one_sided_margin,
    compute_safe_baseline,
    empirical_upper_coverage,
    load_uncertainty_calibration,
    resolve_calibration_margin,
)

EVALUATION_REPORT_PATH = ARTIFACT_DIR / "evaluation_report.json"
MULTIREGION_EVALUATION_REPORT_PATH = (
    ARTIFACT_DIR / "multiregion_evaluation_report.json"
)
PLOTS_DIR = ARTIFACT_DIR / "plots"


def safe_wape(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    """Compute Weighted Absolute Percentage Error, guarding zero denominators."""
    actual_arr = np.asarray(actual, dtype=float).ravel()
    pred_arr = np.asarray(predicted, dtype=float).ravel()
    denom = float(np.sum(np.abs(actual_arr)))
    if np.isclose(denom, 0.0):
        return None
    return float(np.sum(np.abs(actual_arr - pred_arr)) / denom)


def compute_forecast_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    months: np.ndarray,
    uncertainty_kw: float | None = None,
) -> dict[str, Any]:
    """Compute comprehensive accuracy, peak-risk, winter, and coverage metrics."""
    y_true = np.asarray(actual, dtype=float).ravel()
    y_pred = np.asarray(predicted, dtype=float).ravel()
    m_arr = np.asarray(months, dtype=int).ravel()

    if not (y_true.shape == y_pred.shape == m_arr.shape) or y_true.size == 0:
        raise ValueError("actual, predicted, and months must share non-empty 1D shapes")

    errors = y_pred - y_true  # positive = overprediction, negative = underprediction
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    wape = safe_wape(y_true, y_pred)
    mean_bias = float(np.mean(errors))

    # Winter metrics (Dec, Jan, Feb) and Summer metrics (Mar, Apr, May, Jun)
    winter_mask = np.isin(m_arr, [12, 1, 2])
    winter_mae = float(np.mean(abs_errors[winter_mask])) if winter_mask.any() else None
    winter_rmse = (
        float(np.sqrt(np.mean(errors[winter_mask] ** 2)))
        if winter_mask.any()
        else None
    )

    summer_mask = np.isin(m_arr, [3, 4, 5, 6])
    summer_mae = float(np.mean(abs_errors[summer_mask])) if summer_mask.any() else None
    summer_rmse = (
        float(np.sqrt(np.mean(errors[summer_mask] ** 2)))
        if summer_mask.any()
        else None
    )

    # High-demand (>= 85th percentile) & Peak-load (>= 90th percentile)
    high_thresh = float(np.quantile(y_true, 0.85))
    peak_thresh = float(np.quantile(y_true, 0.90))
    high_mask = y_true >= high_thresh
    peak_mask = y_true >= peak_thresh

    high_mae = float(np.mean(abs_errors[high_mask]))
    high_rmse = float(np.sqrt(np.mean(errors[high_mask] ** 2)))
    high_bias = float(np.mean(errors[high_mask]))

    peak_underpred_kw = np.maximum(0.0, y_true[peak_mask] - y_pred[peak_mask])
    peak_mean_underpred = float(np.mean(peak_underpred_kw))
    peak_underpred_rate = float(np.mean(y_pred[peak_mask] < y_true[peak_mask]))
    peak_mae = float(np.mean(abs_errors[peak_mask]))

    coverage = (
        round(empirical_upper_coverage(y_true, y_pred, uncertainty_kw), 4)
        if uncertainty_kw is not None
        else None
    )

    return {
        "sample_count": int(y_true.size),
        "mae_kw": round(mae, 4),
        "rmse_kw": round(rmse, 4),
        "wape": round(wape, 4) if wape is not None else None,
        "mean_bias_kw": round(mean_bias, 4),
        "winter_sample_count": int(winter_mask.sum()),
        "winter_mae_kw": round(winter_mae, 4) if winter_mae is not None else None,
        "winter_rmse_kw": round(winter_rmse, 4) if winter_rmse is not None else None,
        "summer_sample_count": int(summer_mask.sum()),
        "summer_mae_kw": round(summer_mae, 4) if summer_mae is not None else None,
        "summer_rmse_kw": round(summer_rmse, 4) if summer_rmse is not None else None,
        "high_demand_threshold_kw": round(high_thresh, 3),
        "high_demand_mae_kw": round(high_mae, 4),
        "high_demand_rmse_kw": round(high_rmse, 4),
        "high_demand_bias_kw": round(high_bias, 4),
        "peak_load_threshold_kw": round(peak_thresh, 3),
        "peak_load_mae_kw": round(peak_mae, 4),
        "peak_load_mean_underprediction_kw": round(peak_mean_underpred, 4),
        "peak_load_underprediction_rate": round(peak_underpred_rate, 4),
        "uncertainty_margin_kw": uncertainty_kw,
        "empirical_uncertainty_coverage": coverage,
    }


def _weather_sensitivity_experiment(
    model: Any,
    df: pd.DataFrame,
    baseline_series: np.ndarray,
    test_origins: np.ndarray,
    y_true: np.ndarray,
    feature_columns: tuple[str, ...],
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Measure RF forecast degradation under simulated weather forecast errors."""
    rng = np.random.default_rng(seed + 101)
    noise_levels = [
        (0.0, 0.0, "perfect_realised_weather"),
        (1.0, 5.0, "low_weather_noise"),
        (2.0, 8.0, "moderate_weather_noise"),
        (3.0, 12.0, "high_weather_noise"),
    ]
    results: list[dict[str, Any]] = []

    for temp_std, hum_std, label in noise_levels:
        if temp_std == 0.0:
            perturbed_df = df
        else:
            perturbed_df = df.copy()
            perturbed_df["temperature_c"] = (
                perturbed_df["temperature_c"]
                + rng.normal(0.0, temp_std, size=len(perturbed_df))
            )
            perturbed_df["humidity_pct"] = np.clip(
                perturbed_df["humidity_pct"]
                + rng.normal(0.0, hum_std, size=len(perturbed_df)),
                0.0,
                100.0,
            )

        wx_cal = build_weather_calendar_features(perturbed_df)
        preds = recursive_forecast_batch(
            model=model,
            weather_calendar_df=wx_cal,
            baseline_series=baseline_series,
            origin_indices=test_origins,
            horizon_hours=HORIZON_HOURS,
            feature_columns=feature_columns,
        )
        mae = float(np.mean(np.abs(y_true - preds)))
        rmse = float(np.sqrt(np.mean((y_true - preds) ** 2)))
        results.append(
            {
                "scenario": label,
                "temp_noise_std_c": temp_std,
                "humidity_noise_std_pct": hum_std,
                "mae_kw": round(mae, 4),
                "rmse_kw": round(rmse, 4),
            }
        )

    return results


def _generate_plots(
    plots_dir: Path,
    timestamps: np.ndarray,
    y_true: np.ndarray,
    rf_preds: np.ndarray,
    naive_preds: np.ndarray,
    months: np.ndarray,
    rf_metrics: dict[str, Any],
    naive_metrics: dict[str, Any],
    rf_margin_kw: float,
) -> list[str]:
    """Create evaluation diagnostic plots and return saved file paths."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Actual vs predicted (7 consecutive 24h non-overlapping days from test set)
    # Stride 6h -> every 4th origin is 24h apart
    step_24h = 4
    sample_origins = min(7, len(y_true) // step_24h)
    ts_slice = timestamps[::step_24h][:sample_origins].ravel()
    act_slice = y_true[::step_24h][:sample_origins].ravel()
    rf_slice = rf_preds[::step_24h][:sample_origins].ravel()
    nv_slice = naive_preds[::step_24h][:sample_origins].ravel()

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(ts_slice, act_slice, label="Actual Baseline (Synthetic)", color="#111827", linewidth=2.0)
    ax.plot(ts_slice, rf_slice, label="Random Forest (24h Recursive)", color="#2563eb", linewidth=1.6)
    ax.plot(ts_slice, nv_slice, label="Seasonal Naive (t - 24h)", color="#9ca3af", linestyle="--", linewidth=1.4)
    ax.set_title("FrostGrid Test Sample: Actual vs Predicted Baseline Demand")
    ax.set_ylabel("Demand (kW)")
    ax.set_xlabel("Timestamp")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p1 = plots_dir / "actual_vs_predicted.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Forecast errors distribution
    rf_err = (rf_preds - y_true).ravel()
    nv_err = (naive_preds - y_true).ravel()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(nv_err, bins=60, alpha=0.45, label="Seasonal Naive Error", color="#6b7280", density=True)
    ax.hist(rf_err, bins=60, alpha=0.6, label="Random Forest Error", color="#2563eb", density=True)
    ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.2)
    ax.set_title("24-Hour Forecast Error Distribution (Predicted - Actual)")
    ax.set_xlabel("Forecast Error (kW)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p2 = plots_dir / "forecast_errors.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Random Forest vs Seasonal Naive metric comparison
    labels = ["Overall MAE", "Overall RMSE", "Winter MAE", "High-Demand MAE"]
    rf_vals = [
        rf_metrics["mae_kw"],
        rf_metrics["rmse_kw"],
        rf_metrics["winter_mae_kw"] or 0.0,
        rf_metrics["high_demand_mae_kw"],
    ]
    nv_vals = [
        naive_metrics["mae_kw"],
        naive_metrics["rmse_kw"],
        naive_metrics["winter_mae_kw"] or 0.0,
        naive_metrics["high_demand_mae_kw"],
    ]
    x_pos = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x_pos - width / 2, rf_vals, width, label="Random Forest", color="#2563eb")
    ax.bar(x_pos + width / 2, nv_vals, width, label="Seasonal Naive", color="#9ca3af")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Error (kW)")
    ax.set_title("Random Forest vs Seasonal Naive Benchmark (Test Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p3 = plots_dir / "rf_vs_seasonal_naive.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Winter forecasting performance
    winter_mask = np.isin(months, [12, 1, 2])
    fig, ax = plt.subplots(figsize=(11, 4.5))
    if winter_mask.any():
        w_ts = timestamps[winter_mask][:168]
        w_act = y_true[winter_mask][:168]
        w_rf = rf_preds[winter_mask][:168]
        w_nv = naive_preds[winter_mask][:168]
        ax.plot(w_ts, w_act, label="Actual Winter Baseline", color="#111827", linewidth=1.8)
        ax.plot(w_ts, w_rf, label="Random Forest", color="#2563eb", linewidth=1.5)
        ax.plot(w_ts, w_nv, label="Seasonal Naive", color="#9ca3af", linestyle="--", linewidth=1.2)
    ax.set_title("Winter Test Slice Performance (Dec-Feb)")
    ax.set_ylabel("Demand (kW)")
    ax.set_xlabel("Timestamp")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p4 = plots_dir / "winter_forecasting_performance.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Peak-load prediction scatter
    y_flat = y_true.ravel()
    rf_flat = rf_preds.ravel()
    nv_flat = naive_preds.ravel()
    peak_thresh = float(np.quantile(y_flat, 0.90))
    pk = y_flat >= peak_thresh

    fig, ax = plt.subplots(figsize=(6.8, 6.0))
    ax.scatter(y_flat[pk], nv_flat[pk], alpha=0.35, s=14, label="Seasonal Naive", color="#6b7280")
    ax.scatter(y_flat[pk], rf_flat[pk], alpha=0.45, s=14, label="Random Forest", color="#2563eb")
    lim_min = min(float(y_flat[pk].min()), float(rf_flat[pk].min()), float(nv_flat[pk].min())) - 2
    lim_max = max(float(y_flat[pk].max()), float(rf_flat[pk].max()), float(nv_flat[pk].max())) + 2
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.2, label="Ideal y = x")
    ax.set_title(f"Peak-Load Prediction (>= 90th pct: {peak_thresh:.1f} kW)")
    ax.set_xlabel("Actual Baseline Demand (kW)")
    ax.set_ylabel("Predicted Baseline Demand (kW)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p5 = plots_dir / "peak_load_prediction.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Uncertainty coverage envelope on test sample week
    safe_slice = compute_safe_baseline(rf_slice, rf_margin_kw)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(ts_slice, act_slice, label="Actual Baseline", color="#111827", linewidth=1.8)
    ax.plot(ts_slice, rf_slice, label="RF Forecast", color="#2563eb", linewidth=1.4)
    ax.fill_between(
        ts_slice,
        rf_slice,
        safe_slice,
        alpha=0.25,
        color="#3b82f6",
        label=f"+95% Calibrated Margin (+{rf_margin_kw:.2f} kW)",
    )
    ax.axhline(FACILITY_CAPACITY_KW, color="#dc2626", linestyle="--", linewidth=1.3, label="Facility Capacity (60 kW)")
    ax.set_title(
        f"Calibrated Safe Baseline Envelope (Test Coverage = {rf_metrics['empirical_uncertainty_coverage']:.2%})"
    )
    ax.set_ylabel("Demand (kW)")
    ax.set_xlabel("Timestamp")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p6 = plots_dir / "uncertainty_coverage.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def evaluate_model(
    artifact_dir: Path = ARTIFACT_DIR,
    stride_hours: int = 6,
) -> dict[str, Any]:
    """Run rolling 24h evaluation on the untouched chronological test split."""
    model_path = artifact_dir / MODEL_ARTIFACT_PATH.name
    metadata_path = artifact_dir / MODEL_METADATA_PATH.name
    calib_path = artifact_dir / CALIBRATION_ARTIFACT_PATH.name

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact missing at {model_path}")

    model = joblib.load(model_path)
    feature_columns = tuple(FEATURE_COLUMNS)
    model_version = MODEL_VERSION
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        feature_columns = tuple(meta.get("feature_columns", FEATURE_COLUMNS))
        model_version = str(meta.get("model_version", MODEL_VERSION))

    calib = load_uncertainty_calibration(calib_path)
    rf_margin = float(calib["margins_kw"]["ml"])
    naive_margin = float(calib["margins_kw"]["seasonal_naive"])

    df, sim_metadata = load_verified_simulation_data()
    splits = compute_chronological_splits(len(df))
    wx_cal_df = build_weather_calendar_features(df)
    baseline_series = df["actual_baseline_kw"].to_numpy(dtype=float)

    test_origins = np.arange(
        splits.val_end,
        splits.total_rows - HORIZON_HOURS + 1,
        stride_hours,
        dtype=int,
    )
    if len(test_origins) == 0:
        raise ValueError("Test split too short for 24h rolling evaluation")

    y_true = np.array(
        [baseline_series[t0 : t0 + HORIZON_HOURS] for t0 in test_origins],
        dtype=float,
    )
    ts_mat = np.array(
        [df["timestamp"].iloc[t0 : t0 + HORIZON_HOURS].to_numpy() for t0 in test_origins]
    )
    months_mat = np.array(
        [df["month"].iloc[t0 : t0 + HORIZON_HOURS].to_numpy(dtype=int) for t0 in test_origins]
    )

    rf_preds = recursive_forecast_batch(
        model=model,
        weather_calendar_df=wx_cal_df,
        baseline_series=baseline_series,
        origin_indices=test_origins,
        horizon_hours=HORIZON_HOURS,
        feature_columns=feature_columns,
    )
    naive_preds = seasonal_naive_batch(
        baseline_series=baseline_series,
        origin_indices=test_origins,
        horizon_hours=HORIZON_HOURS,
    )

    rf_metrics = compute_forecast_metrics(
        actual=y_true,
        predicted=rf_preds,
        months=months_mat,
        uncertainty_kw=rf_margin,
    )
    naive_metrics = compute_forecast_metrics(
        actual=y_true,
        predicted=naive_preds,
        months=months_mat,
        uncertainty_kw=naive_margin,
    )

    weather_sensitivity = _weather_sensitivity_experiment(
        model=model,
        df=df,
        baseline_series=baseline_series,
        test_origins=test_origins,
        y_true=y_true,
        feature_columns=feature_columns,
    )

    plots = _generate_plots(
        plots_dir=artifact_dir / "plots",
        timestamps=ts_mat,
        y_true=y_true,
        rf_preds=rf_preds,
        naive_preds=naive_preds,
        months=months_mat,
        rf_metrics=rf_metrics,
        naive_metrics=naive_metrics,
        rf_margin_kw=rf_margin,
    )

    rf_beats_naive_mae = rf_metrics["mae_kw"] < naive_metrics["mae_kw"]
    mae_improvement_pct = (
        round((naive_metrics["mae_kw"] - rf_metrics["mae_kw"]) / naive_metrics["mae_kw"] * 100.0, 2)
        if naive_metrics["mae_kw"] > 0
        else None
    )

    report: dict[str, Any] = {
        "model_version": model_version,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "conditional_on_perfect_weather_information": True,
        "weather_condition_note": (
            "Primary test metrics use realised historical Open-Meteo weather over "
            "each 24h horizon and therefore reflect performance conditional on "
            "accurate weather forecasts; see weather_forecast_sensitivity for noisy NWP."
        ),
        "dataset_sha256": sim_metadata["dataset_sha256"],
        "test_period": {
            "start": str(df.loc[splits.val_end, "timestamp"]),
            "end": str(df.loc[splits.total_rows - 1, "timestamp"]),
            "rolling_origin_count": len(test_origins),
            "stride_hours": stride_hours,
            "total_slot_predictions": int(y_true.size),
        },
        "random_forest": rf_metrics,
        "seasonal_naive": naive_metrics,
        "comparison": {
            "rf_outperforms_seasonal_naive_mae": rf_beats_naive_mae,
            "mae_improvement_pct": mae_improvement_pct,
        },
        "weather_forecast_sensitivity": weather_sensitivity,
        "plots": [str(Path(p).relative_to(artifact_dir.parents[1])).replace("\\", "/") for p in plots],
    }

    out_path = artifact_dir / EVALUATION_REPORT_PATH.name
    out_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    return report


def evaluate_multiregion_model(
    artifact_dir: Path = ARTIFACT_DIR,
    stride_hours: int = 12,
    unseen_city: str = "shimla",
) -> dict[str, Any]:
    """Evaluate multi-region RF vs Seasonal Naive, Jaipur-only RF, and unseen city."""
    mr_model_path = artifact_dir / MULTIREGION_MODEL_ARTIFACT_PATH.name
    mr_meta_path = artifact_dir / MULTIREGION_MODEL_METADATA_PATH.name
    mr_calib_path = artifact_dir / MULTIREGION_CALIBRATION_ARTIFACT_PATH.name
    jaipur_model_path = artifact_dir / MODEL_ARTIFACT_PATH.name

    if not mr_model_path.exists():
        raise FileNotFoundError(f"Multi-region model missing at {mr_model_path}")

    mr_model = joblib.load(mr_model_path)
    mr_features = tuple(MULTIREGION_FEATURE_COLUMNS)
    mr_version = f"{MODEL_VERSION}-multiregion"
    if mr_meta_path.exists():
        m_meta = json.loads(mr_meta_path.read_text(encoding="utf-8"))
        mr_features = tuple(m_meta.get("feature_columns", MULTIREGION_FEATURE_COLUMNS))
        mr_version = str(m_meta.get("model_version", mr_version))

    mr_calib = load_uncertainty_calibration(mr_calib_path)
    global_ml_margin = float(mr_calib["global_margins_kw"]["ml"])
    global_nv_margin = float(mr_calib["global_margins_kw"]["seasonal_naive"])

    df, sim_metadata = load_verified_multiregion_data()

    per_city: dict[str, Any] = {}
    all_true: list[np.ndarray] = []
    all_rf: list[np.ndarray] = []
    all_nv: list[np.ndarray] = []
    all_months: list[np.ndarray] = []
    all_cdd: list[np.ndarray] = []
    all_rf_reg_cov: list[np.ndarray] = []
    all_rf_glb_cov: list[np.ndarray] = []
    all_nv_reg_cov: list[np.ndarray] = []

    jaipur_comparison: dict[str, Any] = {}
    jaipur_model = joblib.load(jaipur_model_path) if jaipur_model_path.exists() else None
    jaipur_calib = (
        load_uncertainty_calibration(artifact_dir / CALIBRATION_ARTIFACT_PATH.name)
        if (artifact_dir / CALIBRATION_ARTIFACT_PATH.name).exists()
        else None
    )

    sens_acc: dict[str, list[np.ndarray]] = {
        "perfect_realised_weather": [],
        "low_weather_noise": [],
        "moderate_weather_noise": [],
        "high_weather_noise": [],
    }
    rng = np.random.default_rng(RANDOM_SEED + 303)
    noise_levels = [
        (0.0, 0.0, "perfect_realised_weather"),
        (1.0, 5.0, "low_weather_noise"),
        (2.0, 8.0, "moderate_weather_noise"),
        (3.0, 12.0, "high_weather_noise"),
    ]

    for loc_id, grp in df.groupby("location_id", sort=False):
        loc_str = str(loc_id)
        ordered = grp.sort_values("timestamp").reset_index(drop=True)
        splits = compute_chronological_splits(len(ordered))
        wx_cal = build_weather_calendar_features(ordered)
        baseline_arr = ordered["actual_baseline_kw"].to_numpy(dtype=float)

        test_origins = np.arange(
            splits.val_end,
            splits.total_rows - HORIZON_HOURS + 1,
            stride_hours,
            dtype=int,
        )
        y_true = np.array(
            [baseline_arr[t0 : t0 + HORIZON_HOURS] for t0 in test_origins],
            dtype=float,
        )
        months_mat = np.array(
            [ordered["month"].iloc[t0 : t0 + HORIZON_HOURS].to_numpy(dtype=int) for t0 in test_origins]
        )
        cdd_mat = np.array(
            [ordered["cooling_degree"].iloc[t0 : t0 + HORIZON_HOURS].to_numpy(dtype=float) for t0 in test_origins]
        )

        rf_preds = recursive_forecast_batch(
            model=mr_model,
            weather_calendar_df=wx_cal,
            baseline_series=baseline_arr,
            origin_indices=test_origins,
            horizon_hours=HORIZON_HOURS,
            feature_columns=mr_features,
        )
        nv_preds = seasonal_naive_batch(
            baseline_series=baseline_arr,
            origin_indices=test_origins,
            horizon_hours=HORIZON_HOURS,
        )

        reg_ml_margin, _ = resolve_calibration_margin(mr_calib, "ml", loc_str)
        reg_nv_margin, _ = resolve_calibration_margin(mr_calib, "seasonal_naive", loc_str)

        rf_m = compute_forecast_metrics(y_true, rf_preds, months_mat, uncertainty_kw=reg_ml_margin)
        rf_m["global_margin_kw"] = global_ml_margin
        rf_m["global_margin_coverage"] = round(
            empirical_upper_coverage(y_true, rf_preds, global_ml_margin), 4
        )
        nv_m = compute_forecast_metrics(y_true, nv_preds, months_mat, uncertainty_kw=reg_nv_margin)

        per_city[loc_str] = {
            "multiregion_rf": rf_m,
            "seasonal_naive": nv_m,
        }

        if loc_str == "jaipur" and jaipur_model is not None and jaipur_calib is not None:
            j_preds = recursive_forecast_batch(
                model=jaipur_model,
                weather_calendar_df=wx_cal,
                baseline_series=baseline_arr,
                origin_indices=test_origins,
                horizon_hours=HORIZON_HOURS,
                feature_columns=FEATURE_COLUMNS,
            )
            j_margin = float(jaipur_calib["margins_kw"]["ml"])
            jaipur_comparison = {
                "jaipur_only_rf": compute_forecast_metrics(
                    y_true, j_preds, months_mat, uncertainty_kw=j_margin
                ),
                "multiregion_rf": rf_m,
                "seasonal_naive": nv_m,
            }

        all_true.append(y_true)
        all_rf.append(rf_preds)
        all_nv.append(nv_preds)
        all_months.append(months_mat)
        all_cdd.append(cdd_mat)
        all_rf_reg_cov.append((y_true <= rf_preds + reg_ml_margin).ravel())
        all_rf_glb_cov.append((y_true <= rf_preds + global_ml_margin).ravel())
        all_nv_reg_cov.append((y_true <= nv_preds + reg_nv_margin).ravel())

        # Weather sensitivity per city
        for temp_std, hum_std, label in noise_levels:
            if temp_std == 0.0:
                sens_preds = rf_preds
            else:
                pert = ordered.copy()
                pert["temperature_c"] = pert["temperature_c"] + rng.normal(
                    0.0, temp_std, size=len(pert)
                )
                pert["humidity_pct"] = np.clip(
                    pert["humidity_pct"] + rng.normal(0.0, hum_std, size=len(pert)),
                    0.0,
                    100.0,
                )
                pert_wx = build_weather_calendar_features(pert)
                sens_preds = recursive_forecast_batch(
                    model=mr_model,
                    weather_calendar_df=pert_wx,
                    baseline_series=baseline_arr,
                    origin_indices=test_origins,
                    horizon_hours=HORIZON_HOURS,
                    feature_columns=mr_features,
                )
            sens_acc[label].append(np.abs(y_true - sens_preds).ravel())

    pooled_true = np.concatenate(all_true, axis=0)
    pooled_rf = np.concatenate(all_rf, axis=0)
    pooled_nv = np.concatenate(all_nv, axis=0)
    pooled_months = np.concatenate(all_months, axis=0)
    pooled_cdd = np.concatenate(all_cdd, axis=0)

    overall_rf = compute_forecast_metrics(
        pooled_true, pooled_rf, pooled_months, uncertainty_kw=global_ml_margin
    )
    overall_rf["regional_calibration_coverage"] = round(
        float(np.mean(np.concatenate(all_rf_reg_cov))), 4
    )
    overall_nv = compute_forecast_metrics(
        pooled_true, pooled_nv, pooled_months, uncertainty_kw=global_nv_margin
    )
    overall_nv["regional_calibration_coverage"] = round(
        float(np.mean(np.concatenate(all_nv_reg_cov))), 4
    )

    # Warm-cooling (cooling_degree > 0) and overload (> 60 kW) subsets
    y_flat = pooled_true.ravel()
    rf_flat = pooled_rf.ravel()
    nv_flat = pooled_nv.ravel()
    cdd_mask = pooled_cdd.ravel() > 0.0
    overload_mask = y_flat > FACILITY_CAPACITY_KW

    condition_subsets = {
        "warm_cooling_active": {
            "sample_count": int(cdd_mask.sum()),
            "rf_mae_kw": round(float(np.mean(np.abs(y_flat[cdd_mask] - rf_flat[cdd_mask]))), 4),
            "naive_mae_kw": round(float(np.mean(np.abs(y_flat[cdd_mask] - nv_flat[cdd_mask]))), 4),
        },
        "baseline_overload_gt_60kw": {
            "sample_count": int(overload_mask.sum()),
            "rf_mae_kw": round(float(np.mean(np.abs(y_flat[overload_mask] - rf_flat[overload_mask]))), 4)
            if overload_mask.any()
            else None,
            "naive_mae_kw": round(float(np.mean(np.abs(y_flat[overload_mask] - nv_flat[overload_mask]))), 4)
            if overload_mask.any()
            else None,
            "rf_mean_bias_kw": round(float(np.mean(rf_flat[overload_mask] - y_flat[overload_mask])), 4)
            if overload_mask.any()
            else None,
        },
    }

    # Unseen-location (Leave-One-City-Out) evaluation
    loco_model, _ = train_multiregion_model(
        artifact_dir=artifact_dir,
        exclude_locations=(unseen_city,),
        save_artifacts=False,
    )
    # Calibrate conservative fallback margin using only the remaining 5 cities
    loco_calib_true: list[np.ndarray] = []
    loco_calib_preds: list[np.ndarray] = []
    for loc_id, grp in df[df["location_id"] != unseen_city].groupby("location_id", sort=False):
        ordered = grp.sort_values("timestamp").reset_index(drop=True)
        splits = compute_chronological_splits(len(ordered))
        wx_cal = build_weather_calendar_features(ordered)
        b_arr = ordered["actual_baseline_kw"].to_numpy(dtype=float)
        c_origins = np.arange(
            splits.val_select_end,
            splits.val_end - HORIZON_HOURS + 1,
            24,
            dtype=int,
        )
        loco_calib_true.append(
            np.array([b_arr[t0 : t0 + HORIZON_HOURS] for t0 in c_origins], dtype=float)
        )
        loco_calib_preds.append(
            recursive_forecast_batch(
                model=loco_model,
                weather_calendar_df=wx_cal,
                baseline_series=b_arr,
                origin_indices=c_origins,
                horizon_hours=HORIZON_HOURS,
                feature_columns=mr_features,
            )
        )
    loco_fallback_margin = calibrate_one_sided_margin(
        np.concatenate(loco_calib_true, axis=0),
        np.concatenate(loco_calib_preds, axis=0),
        quantile=float(mr_calib["quantile"]),
    )

    held_df = df[df["location_id"] == unseen_city].sort_values("timestamp").reset_index(drop=True)
    held_splits = compute_chronological_splits(len(held_df))
    held_wx = build_weather_calendar_features(held_df)
    held_base = held_df["actual_baseline_kw"].to_numpy(dtype=float)
    held_origins = np.arange(
        held_splits.val_end,
        held_splits.total_rows - HORIZON_HOURS + 1,
        stride_hours,
        dtype=int,
    )
    held_true = np.array(
        [held_base[t0 : t0 + HORIZON_HOURS] for t0 in held_origins],
        dtype=float,
    )
    held_months = np.array(
        [held_df["month"].iloc[t0 : t0 + HORIZON_HOURS].to_numpy(dtype=int) for t0 in held_origins]
    )
    held_rf_preds = recursive_forecast_batch(
        model=loco_model,
        weather_calendar_df=held_wx,
        baseline_series=held_base,
        origin_indices=held_origins,
        horizon_hours=HORIZON_HOURS,
        feature_columns=mr_features,
    )
    held_nv_preds = seasonal_naive_batch(
        baseline_series=held_base,
        origin_indices=held_origins,
        horizon_hours=HORIZON_HOURS,
    )
    unseen_eval = {
        "held_out_city": unseen_city,
        "trained_on_cities": [c for c in df["location_id"].unique() if c != unseen_city],
        "fallback_margin_kw": loco_fallback_margin,
        "loco_rf": compute_forecast_metrics(
            held_true, held_rf_preds, held_months, uncertainty_kw=loco_fallback_margin
        ),
        "seasonal_naive": compute_forecast_metrics(
            held_true, held_nv_preds, held_months, uncertainty_kw=global_nv_margin
        ),
    }

    # Plots: per-city MAE comparison + unseen-city sample week
    plots_dir = artifact_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    cities = list(per_city.keys())
    rf_city_maes = [per_city[c]["multiregion_rf"]["mae_kw"] for c in cities]
    nv_city_maes = [per_city[c]["seasonal_naive"]["mae_kw"] for c in cities]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x_pos = np.arange(len(cities))
    w = 0.35
    ax.bar(x_pos - w / 2, rf_city_maes, w, label="Multi-Region RF", color="#2563eb")
    ax.bar(x_pos + w / 2, nv_city_maes, w, label="Seasonal Naive", color="#9ca3af")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cities)
    ax.set_ylabel("MAE (kW)")
    ax.set_title("Per-City 24h Test MAE: Multi-Region Random Forest vs Seasonal Naive")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p_city = plots_dir / "multiregion_city_mae.png"
    fig.savefig(p_city, dpi=140)
    plt.close(fig)

    # Unseen city sample week plot (last 7 non-overlapping days in test)
    step_24 = 2 if stride_hours == 12 else 1
    u_ts = np.array(
        [held_df["timestamp"].iloc[t0 : t0 + HORIZON_HOURS].to_numpy() for t0 in held_origins]
    )[::step_24][-7:].ravel()
    u_act = held_true[::step_24][-7:].ravel()
    u_rf = held_rf_preds[::step_24][-7:].ravel()
    u_nv = held_nv_preds[::step_24][-7:].ravel()

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.plot(u_ts, u_act, label=f"Actual ({unseen_city}, synthetic)", color="#111827", linewidth=1.8)
    ax.plot(u_ts, u_rf, label="Unseen-City LOCO RF", color="#2563eb", linewidth=1.5)
    ax.plot(u_ts, u_nv, label="Seasonal Naive", color="#9ca3af", linestyle="--", linewidth=1.2)
    ax.set_title(f"Unseen-Location Generalisation ({unseen_city}): Zero-Shot Forecast Week")
    ax.set_ylabel("Baseline Demand (kW)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p_unseen = plots_dir / f"unseen_location_{unseen_city}.png"
    fig.savefig(p_unseen, dpi=140)
    plt.close(fig)

    weather_sensitivity = [
        {
            "scenario": label,
            "temp_noise_std_c": temp_std,
            "humidity_noise_std_pct": hum_std,
            "mae_kw": round(float(np.mean(np.concatenate(sens_acc[label]))), 4),
        }
        for temp_std, hum_std, label in noise_levels
    ]

    report: dict[str, Any] = {
        "model_version": mr_version,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "is_synthetic_demand": True,
        "conditional_on_perfect_weather_information": True,
        "chronological_summer_note": (
            "With chronological 70/15/15 splitting over 2023-2025, the untouched test "
            "period spans 2025-07-20 to 2025-12-31 (0 rows in Mar-Jun); warm-weather "
            "cooling performance in test is therefore reported via warm_cooling_active "
            "(cooling_degree > 0)."
        ),
        "dataset_sha256": sim_metadata["dataset_sha256"],
        "overall": {
            "multiregion_rf": overall_rf,
            "seasonal_naive": overall_nv,
        },
        "per_city": per_city,
        "jaipur_single_vs_multiregion": jaipur_comparison,
        "condition_subsets": condition_subsets,
        "weather_forecast_sensitivity": weather_sensitivity,
        "unseen_location_evaluation": unseen_eval,
        "plots": [
            str(p_city.relative_to(artifact_dir.parents[1])).replace("\\", "/"),
            str(p_unseen.relative_to(artifact_dir.parents[1])).replace("\\", "/"),
        ],
    }

    out_path = artifact_dir / MULTIREGION_EVALUATION_REPORT_PATH.name
    out_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    return report


def main() -> None:
    """CLI entry point for rolling test evaluation."""
    report = evaluate_model()
    rf = report["random_forest"]
    nv = report["seasonal_naive"]
    print("=" * 65)
    print("ENERGYFORECAST TEST EVALUATION REPORT (24h Rolling Origins)")
    print("=" * 65)
    print(f"Note: {report['weather_condition_note']}")
    print(f"Test period: {report['test_period']['start']} -> {report['test_period']['end']}")
    print(f"Origins: {report['test_period']['rolling_origin_count']} | "
          f"Slots: {report['test_period']['total_slot_predictions']:,}")
    print("-" * 65)
    print(f"{'Metric':<32} {'Random Forest':>14} {'Seasonal Naive':>16}")
    print("-" * 65)
    print(f"{'MAE (kW)':<32} {rf['mae_kw']:>14.4f} {nv['mae_kw']:>16.4f}")
    print(f"{'RMSE (kW)':<32} {rf['rmse_kw']:>14.4f} {nv['rmse_kw']:>16.4f}")
    print(f"{'WAPE':<32} {rf['wape']:>14.4f} {nv['wape']:>16.4f}")
    print(f"{'Mean Bias (kW)':<32} {rf['mean_bias_kw']:>14.4f} {nv['mean_bias_kw']:>16.4f}")
    print(f"{'Winter MAE (kW)':<32} {rf['winter_mae_kw']:>14.4f} {nv['winter_mae_kw']:>16.4f}")
    print(f"{'High-Demand MAE (kW)':<32} {rf['high_demand_mae_kw']:>14.4f} {nv['high_demand_mae_kw']:>16.4f}")
    print(f"{'Peak Underpred Mean (kW)':<32} {rf['peak_load_mean_underprediction_kw']:>14.4f} {nv['peak_load_mean_underprediction_kw']:>16.4f}")
    print(f"{'95% Margin (kW)':<32} {rf['uncertainty_margin_kw']:>14.4f} {nv['uncertainty_margin_kw']:>16.4f}")
    print(f"{'Empirical Test Coverage':<32} {rf['empirical_uncertainty_coverage']:>14.4f} {nv['empirical_uncertainty_coverage']:>16.4f}")
    print("-" * 65)
    print("Weather sensitivity (RF MAE):")
    for row in report["weather_forecast_sensitivity"]:
        print(f"  {row['scenario']:<26} temp_std={row['temp_noise_std_c']}C -> MAE={row['mae_kw']} kW")
    print(f"Saved report: {EVALUATION_REPORT_PATH}")
    print("=" * 65)

    if (ARTIFACT_DIR / MULTIREGION_MODEL_ARTIFACT_PATH.name).exists():
        mr = evaluate_multiregion_model()
        ov = mr["overall"]
        print("\n" + "=" * 65)
        print("ENERGYFORECAST MULTI-REGION EVALUATION SUMMARY (6 CITIES)")
        print("=" * 65)
        print(
            f"Overall MR-RF MAE={ov['multiregion_rf']['mae_kw']:.4f} kW, "
            f"RMSE={ov['multiregion_rf']['rmse_kw']:.4f} kW, "
            f"RegCov={ov['multiregion_rf']['regional_calibration_coverage']:.4f} | "
            f"Naive MAE={ov['seasonal_naive']['mae_kw']:.4f} kW"
        )
        for city, cdata in mr["per_city"].items():
            cm = cdata["multiregion_rf"]
            nm = cdata["seasonal_naive"]
            print(
                f"  {city:12s} | MR-RF MAE={cm['mae_kw']:6.3f}, RegCov={cm['empirical_uncertainty_coverage']:.3f} | "
                f"Naive MAE={nm['mae_kw']:6.3f}"
            )
        un = mr["unseen_location_evaluation"]
        print(
            f"Unseen city ({un['held_out_city']}): LOCO-RF MAE={un['loco_rf']['mae_kw']:.4f} kW "
            f"(cov={un['loco_rf']['empirical_uncertainty_coverage']:.4f}) vs "
            f"Naive MAE={un['seasonal_naive']['mae_kw']:.4f} kW"
        )
        print(f"Saved report: {MULTIREGION_EVALUATION_REPORT_PATH}")
        print("=" * 65)


if __name__ == "__main__":
    main()
