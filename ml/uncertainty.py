"""One-sided conformal/residual uncertainty calibration and capacity risk helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ml.config import (
    ARTIFACT_DIR,
    CALIBRATION_ARTIFACT_NAME,
    HORIZON_HOURS,
    MODEL_ARTIFACT_NAME,
    MODEL_METADATA_NAME,
    MODEL_VERSION,
    MULTIREGION_CALIBRATION_ARTIFACT_NAME,
    MULTIREGION_MODEL_ARTIFACT_NAME,
    MULTIREGION_MODEL_METADATA_NAME,
    UNCERTAINTY_QUANTILE,
)

CALIBRATION_ARTIFACT_PATH = ARTIFACT_DIR / CALIBRATION_ARTIFACT_NAME
MULTIREGION_CALIBRATION_ARTIFACT_PATH = (
    ARTIFACT_DIR / MULTIREGION_CALIBRATION_ARTIFACT_NAME
)


def calibrate_one_sided_margin(
    actual: np.ndarray,
    predicted: np.ndarray,
    quantile: float = UNCERTAINTY_QUANTILE,
) -> float:
    """Compute a non-negative additive one-sided uncertainty margin.

    Uses the empirical quantile of residuals ``actual - predicted`` so that
    ``predicted + margin`` bounds ``actual`` from above at approximately the
    configured calibration quantile.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}")

    actual_arr = np.asarray(actual, dtype=float).ravel()
    pred_arr = np.asarray(predicted, dtype=float).ravel()
    if actual_arr.shape != pred_arr.shape or actual_arr.size == 0:
        raise ValueError("actual and predicted arrays must be non-empty with equal shape")
    if not (np.isfinite(actual_arr).all() and np.isfinite(pred_arr).all()):
        raise ValueError("actual and predicted arrays must be finite")

    residuals = actual_arr - pred_arr
    return round(max(0.0, float(np.quantile(residuals, quantile))), 4)


def compute_safe_baseline(
    baseline_kw: np.ndarray | float,
    uncertainty_kw: np.ndarray | float,
) -> np.ndarray | float:
    """Compute safe baseline demand: ``baseline_kw + uncertainty_kw``."""
    if isinstance(baseline_kw, (int, float)) and isinstance(uncertainty_kw, (int, float)):
        return float(baseline_kw) + float(uncertainty_kw)
    return np.asarray(baseline_kw, dtype=float) + np.asarray(uncertainty_kw, dtype=float)


def compute_available_capacity(
    capacity_kw: np.ndarray | float,
    safe_baseline_kw: np.ndarray | float,
) -> np.ndarray | float:
    """Compute remaining capacity: ``capacity_kw - safe_baseline_kw``.

    Never clips negative values to zero; negative values signal an infeasible or
    overloaded condition.
    """
    if isinstance(capacity_kw, (int, float)) and isinstance(safe_baseline_kw, (int, float)):
        return float(capacity_kw) - float(safe_baseline_kw)
    return np.asarray(capacity_kw, dtype=float) - np.asarray(safe_baseline_kw, dtype=float)


def empirical_upper_coverage(
    actual: np.ndarray,
    predicted: np.ndarray,
    uncertainty_kw: float,
) -> float:
    """Compute fraction of observations satisfying ``actual <= predicted + uncertainty_kw``."""
    actual_arr = np.asarray(actual, dtype=float).ravel()
    pred_arr = np.asarray(predicted, dtype=float).ravel()
    if actual_arr.shape != pred_arr.shape or actual_arr.size == 0:
        raise ValueError("actual and predicted must be non-empty with matching shapes")
    safe_upper = compute_safe_baseline(pred_arr, uncertainty_kw)
    return float(np.mean(actual_arr <= safe_upper))


def load_uncertainty_calibration(
    calibration_path: Path = CALIBRATION_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Load calibrated uncertainty margins; never fall back silently to zero."""
    if not calibration_path.exists():
        raise FileNotFoundError(
            f"Uncertainty calibration artifact missing at {calibration_path}. "
            "Run `python -m ml.uncertainty` first."
        )

    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    margins = payload.get("margins_kw")
    if not isinstance(margins, dict):
        raise TypeError("Malformed calibration artifact: missing 'margins_kw'")

    for source in ("ml", "seasonal_naive"):
        if source not in margins:
            raise ValueError(f"Calibration artifact missing margin for '{source}'")
        val = float(margins[source])
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid calibrated margin for '{source}': {val}")

    return payload


def calibrate_and_save(
    artifact_dir: Path = ARTIFACT_DIR,
    quantile: float = UNCERTAINTY_QUANTILE,
    stride_hours: int = 6,
) -> dict[str, Any]:
    """Calibrate separate 95th-percentile margins for RF and Seasonal Naive."""
    import joblib

    from ml.baseline import seasonal_naive_batch
    from ml.features import (
        FEATURE_COLUMNS,
        build_weather_calendar_features,
        recursive_forecast_batch,
    )
    from ml.train import compute_chronological_splits, load_verified_simulation_data

    model_path = artifact_dir / MODEL_ARTIFACT_NAME
    metadata_path = artifact_dir / MODEL_METADATA_NAME
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact missing at {model_path}. Run `python -m ml.train` first."
        )

    model = joblib.load(model_path)
    feature_columns = tuple(FEATURE_COLUMNS)
    model_version = MODEL_VERSION
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        feature_columns = tuple(meta.get("feature_columns", FEATURE_COLUMNS))
        model_version = str(meta.get("model_version", MODEL_VERSION))

    df, sim_metadata = load_verified_simulation_data()
    splits = compute_chronological_splits(len(df))
    wx_cal_df = build_weather_calendar_features(df)
    baseline_series = df["actual_baseline_kw"].to_numpy(dtype=float)

    calib_origins = np.arange(
        splits.val_select_end,
        splits.val_end - HORIZON_HOURS + 1,
        stride_hours,
        dtype=int,
    )
    if len(calib_origins) == 0:
        raise ValueError("Calibration slice too short for 24h rolling origins")

    y_true = np.array(
        [baseline_series[t0 : t0 + HORIZON_HOURS] for t0 in calib_origins],
        dtype=float,
    )

    rf_preds = recursive_forecast_batch(
        model=model,
        weather_calendar_df=wx_cal_df,
        baseline_series=baseline_series,
        origin_indices=calib_origins,
        horizon_hours=HORIZON_HOURS,
        feature_columns=feature_columns,
    )
    naive_preds = seasonal_naive_batch(
        baseline_series=baseline_series,
        origin_indices=calib_origins,
        horizon_hours=HORIZON_HOURS,
    )

    rf_margin = calibrate_one_sided_margin(y_true, rf_preds, quantile=quantile)
    naive_margin = calibrate_one_sided_margin(y_true, naive_preds, quantile=quantile)

    rf_cal_cov = empirical_upper_coverage(y_true, rf_preds, rf_margin)
    naive_cal_cov = empirical_upper_coverage(y_true, naive_preds, naive_margin)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "model_version": model_version,
        "quantile": quantile,
        "margins_kw": {
            "ml": rf_margin,
            "seasonal_naive": naive_margin,
        },
        "calibration_coverage": {
            "ml": round(rf_cal_cov, 4),
            "seasonal_naive": round(naive_cal_cov, 4),
        },
        "calibration_period": {
            "start": str(df.loc[splits.val_select_end, "timestamp"]),
            "end": str(df.loc[splits.val_end - 1, "timestamp"]),
            "origin_count": len(calib_origins),
            "slot_sample_count": int(y_true.size),
            "stride_hours": stride_hours,
        },
        "dataset_sha256": sim_metadata["dataset_sha256"],
        "calibrated_at_utc": datetime.now(UTC).isoformat(),
        "interpretation_note": (
            "Empirical quantile calibration over historical validation residuals; "
            "it provides a calibrated historical upper margin and does not represent "
            "a mathematical guarantee of future coverage under distribution shift."
        ),
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifact_dir / CALIBRATION_ARTIFACT_PATH.name
    out_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def resolve_calibration_margin(
    calib_payload: dict[str, Any],
    source: str,
    location_id: str | None = None,
) -> tuple[float, str]:
    """Resolve regional uncertainty margin or explicit global fallback margin.

    Returns:
        Tuple of ``(margin_kw, scope)`` where scope is ``"regional"`` or
        ``"global_fallback"``.
    """
    if source not in ("ml", "seasonal_naive"):
        raise ValueError(f"Unsupported calibration source '{source}'")

    regional = calib_payload.get("regional_margins_kw", {})
    if location_id and isinstance(regional, dict) and location_id in regional:
        loc_entry = regional[location_id]
        if source in loc_entry:
            return float(loc_entry[source]), "regional"

    fallback_map = calib_payload.get("conservative_fallback_margins_kw")
    if isinstance(fallback_map, dict) and source in fallback_map:
        return float(fallback_map[source]), "global_fallback"

    return float(calib_payload["margins_kw"][source]), "global_fallback"


def calibrate_multiregion_and_save(
    artifact_dir: Path = ARTIFACT_DIR,
    quantile: float = UNCERTAINTY_QUANTILE,
    stride_hours: int = 12,
) -> dict[str, Any]:
    """Calibrate global, regional, and fallback 95th-percentile uncertainty margins."""
    import joblib

    from ml.baseline import seasonal_naive_batch
    from ml.features import (
        MULTIREGION_FEATURE_COLUMNS,
        build_weather_calendar_features,
        recursive_forecast_batch,
    )
    from ml.train import compute_chronological_splits, load_verified_multiregion_data

    model_path = artifact_dir / MULTIREGION_MODEL_ARTIFACT_NAME
    metadata_path = artifact_dir / MULTIREGION_MODEL_METADATA_NAME
    if not model_path.exists():
        raise FileNotFoundError(
            f"Multi-region model artifact missing at {model_path}. "
            "Run `python -m ml.train` first."
        )

    model = joblib.load(model_path)
    feature_columns = tuple(MULTIREGION_FEATURE_COLUMNS)
    model_version = f"{MODEL_VERSION}-multiregion"
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        feature_columns = tuple(meta.get("feature_columns", MULTIREGION_FEATURE_COLUMNS))
        model_version = str(meta.get("model_version", model_version))

    df, sim_metadata = load_verified_multiregion_data()

    all_y_true: list[np.ndarray] = []
    all_rf_preds: list[np.ndarray] = []
    all_naive_preds: list[np.ndarray] = []

    regional_margins: dict[str, dict[str, float]] = {}
    regional_calib_coverage: dict[str, dict[str, float]] = {}
    total_origins = 0

    for loc_id, grp in df.groupby("location_id", sort=False):
        ordered = grp.sort_values("timestamp").reset_index(drop=True)
        splits = compute_chronological_splits(len(ordered))
        wx_cal = build_weather_calendar_features(ordered)
        baseline_arr = ordered["actual_baseline_kw"].to_numpy(dtype=float)

        calib_origins = np.arange(
            splits.val_select_end,
            splits.val_end - HORIZON_HOURS + 1,
            stride_hours,
            dtype=int,
        )
        y_true = np.array(
            [baseline_arr[t0 : t0 + HORIZON_HOURS] for t0 in calib_origins],
            dtype=float,
        )
        rf_preds = recursive_forecast_batch(
            model=model,
            weather_calendar_df=wx_cal,
            baseline_series=baseline_arr,
            origin_indices=calib_origins,
            horizon_hours=HORIZON_HOURS,
            feature_columns=feature_columns,
        )
        naive_preds = seasonal_naive_batch(
            baseline_series=baseline_arr,
            origin_indices=calib_origins,
            horizon_hours=HORIZON_HOURS,
        )

        r_ml = calibrate_one_sided_margin(y_true, rf_preds, quantile=quantile)
        r_nv = calibrate_one_sided_margin(y_true, naive_preds, quantile=quantile)
        regional_margins[str(loc_id)] = {"ml": r_ml, "seasonal_naive": r_nv}
        regional_calib_coverage[str(loc_id)] = {
            "ml": round(empirical_upper_coverage(y_true, rf_preds, r_ml), 4),
            "seasonal_naive": round(empirical_upper_coverage(y_true, naive_preds, r_nv), 4),
        }

        all_y_true.append(y_true)
        all_rf_preds.append(rf_preds)
        all_naive_preds.append(naive_preds)
        total_origins += len(calib_origins)

    pooled_true = np.concatenate(all_y_true, axis=0)
    pooled_rf = np.concatenate(all_rf_preds, axis=0)
    pooled_naive = np.concatenate(all_naive_preds, axis=0)

    global_ml = calibrate_one_sided_margin(pooled_true, pooled_rf, quantile=quantile)
    global_naive = calibrate_one_sided_margin(pooled_true, pooled_naive, quantile=quantile)

    conservative_ml = max(
        global_ml, max(v["ml"] for v in regional_margins.values())
    )
    conservative_naive = max(
        global_naive, max(v["seasonal_naive"] for v in regional_margins.values())
    )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "model_version": model_version,
        "quantile": quantile,
        "margins_kw": {
            "ml": global_ml,
            "seasonal_naive": global_naive,
        },
        "global_margins_kw": {
            "ml": global_ml,
            "seasonal_naive": global_naive,
        },
        "conservative_fallback_margins_kw": {
            "ml": round(conservative_ml, 4),
            "seasonal_naive": round(conservative_naive, 4),
        },
        "regional_margins_kw": regional_margins,
        "calibration_coverage": {
            "global": {
                "ml": round(empirical_upper_coverage(pooled_true, pooled_rf, global_ml), 4),
                "seasonal_naive": round(
                    empirical_upper_coverage(pooled_true, pooled_naive, global_naive), 4
                ),
            },
            "regional": regional_calib_coverage,
        },
        "fallback_policy": (
            "Known facilities resolve regional margins when calibrated; unseen or "
            "unknown facilities fall back to conservative_fallback_margins_kw "
            "(max across global and calibrated regional margins). Coverage is empirical "
            "and is not guaranteed for unseen locations."
        ),
        "calibration_period": {
            "origin_count_total": total_origins,
            "slot_sample_count_total": int(pooled_true.size),
            "stride_hours": stride_hours,
        },
        "dataset_sha256": sim_metadata["dataset_sha256"],
        "calibrated_at_utc": datetime.now(UTC).isoformat(),
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifact_dir / MULTIREGION_CALIBRATION_ARTIFACT_PATH.name
    out_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entry point for single-city and multi-region uncertainty calibration."""
    payload = calibrate_and_save()
    print("=" * 60)
    print("FROSTGRID UNCERTAINTY CALIBRATION SUMMARY (JAIPUR)")
    print("=" * 60)
    print(f"Target quantile:          {payload['quantile']}")
    print(f"ML margin (kW):           {payload['margins_kw']['ml']} "
          f"(calib coverage={payload['calibration_coverage']['ml']:.4f})")
    print(f"Seasonal Naive margin:    {payload['margins_kw']['seasonal_naive']} "
          f"(calib coverage={payload['calibration_coverage']['seasonal_naive']:.4f})")
    print(f"Saved calibration:        {CALIBRATION_ARTIFACT_PATH}")
    print("=" * 60)

    if (ARTIFACT_DIR / MULTIREGION_MODEL_ARTIFACT_NAME).exists():
        m_payload = calibrate_multiregion_and_save()
        print("\n" + "=" * 60)
        print("FROSTGRID MULTI-REGION UNCERTAINTY CALIBRATION")
        print("=" * 60)
        print(f"Global margins (kW):      {m_payload['global_margins_kw']}")
        print(f"Conservative fallback:    {m_payload['conservative_fallback_margins_kw']}")
        for loc_id, reg in m_payload["regional_margins_kw"].items():
            print(f"  {loc_id:12s} | ml=+{reg['ml']:.3f} kW | naive=+{reg['seasonal_naive']:.3f} kW")
        print(f"Saved calibration:        {MULTIREGION_CALIBRATION_ARTIFACT_PATH}")
        print("=" * 60)


if __name__ == "__main__":
    main()
