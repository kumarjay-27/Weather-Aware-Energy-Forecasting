"""Production forecasting interface with Pydantic validation and fallback handling."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from data.locations import LOCATION_REGISTRY, resolve_facility_location
from ml.baseline import forecast_seasonal_naive
from ml.config import (
    ARTIFACT_DIR,
    CALIBRATION_ARTIFACT_NAME,
    HISTORY_HOURS,
    MODEL_ARTIFACT_NAME,
    MODEL_METADATA_NAME,
    MODEL_VERSION,
    MULTIREGION_CALIBRATION_ARTIFACT_NAME,
    MULTIREGION_MODEL_ARTIFACT_NAME,
    MULTIREGION_MODEL_METADATA_NAME,
    SCHEMA_VERSION,
    SEASONAL_PERIOD_HOURS,
)
from ml.features import (
    FEATURE_COLUMNS,
    MULTIREGION_FEATURE_COLUMNS,
    recursive_forecast_horizon,
)
from ml.schemas import (
    ForecastError,
    ForecastErrorCode,
    ForecastRequest,
    ForecastResponse,
    ForecastSlot,
    ForecastSource,
)
from ml.uncertainty import load_uncertainty_calibration, resolve_calibration_margin


def _validate_timezone(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ForecastError(
            ForecastErrorCode.INVALID_REQUEST,
            f"Invalid timezone '{tz_name}'",
            {"timezone": tz_name},
        ) from exc


def _parse_request(request: ForecastRequest | dict[str, Any]) -> ForecastRequest:
    """Validate raw dict or ForecastRequest, distinguishing schema mismatches."""
    if isinstance(request, dict):
        raw_schema = request.get("schema_version", SCHEMA_VERSION)
        if raw_schema != SCHEMA_VERSION:
            raise ForecastError(
                ForecastErrorCode.UNSUPPORTED_SCHEMA,
                f"Unsupported schema_version '{raw_schema}'. Expected '{SCHEMA_VERSION}'.",
                {"schema_version": raw_schema, "expected": SCHEMA_VERSION},
            )
        try:
            req = ForecastRequest.model_validate(request)
        except ValidationError as exc:
            raise ForecastError(
                ForecastErrorCode.INVALID_REQUEST,
                "Request validation failed",
                {"validation_errors": exc.errors()},
            ) from exc
    elif isinstance(request, ForecastRequest):
        req = request
        if req.schema_version != SCHEMA_VERSION:
            raise ForecastError(
                ForecastErrorCode.UNSUPPORTED_SCHEMA,
                f"Unsupported schema_version '{req.schema_version}'. Expected '{SCHEMA_VERSION}'.",
                {"schema_version": req.schema_version, "expected": SCHEMA_VERSION},
            )
    else:
        raise ForecastError(
            ForecastErrorCode.INVALID_REQUEST,
            f"Unsupported request type: {type(request).__name__}",
        )

    return req


def _prepare_history(
    req: ForecastRequest,
    tz: ZoneInfo,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Validate historical observations and check 24h vs 168h completeness."""
    forecast_start = req.forecast_start.astimezone(tz)

    obs_rows = [
        {
            "timestamp": obs.timestamp.astimezone(tz),
            "actual_baseline_kw": float(obs.actual_baseline_kw),
        }
        for obs in req.recent_observations
    ]
    obs_df = pd.DataFrame(obs_rows).sort_values("timestamp").reset_index(drop=True)

    if (obs_df["timestamp"] >= forecast_start).any():
        raise ForecastError(
            ForecastErrorCode.INVALID_REQUEST,
            "recent_observations must strictly precede forecast_start",
            {"forecast_start": forecast_start.isoformat()},
        )

    lookup = obs_df.set_index("timestamp")["actual_baseline_kw"]

    # Check 24h completeness (minimum for seasonal naive fallback)
    window_24 = [
        forecast_start - timedelta(hours=SEASONAL_PERIOD_HOURS - i)
        for i in range(SEASONAL_PERIOD_HOURS)
    ]
    missing_24 = [ts for ts in window_24 if ts not in lookup.index]
    if missing_24:
        raise ForecastError(
            ForecastErrorCode.INSUFFICIENT_HISTORY,
            f"At least {SEASONAL_PERIOD_HOURS} complete preceding hourly observations "
            "are required immediately before forecast_start.",
            {
                "required_minimum_hours": SEASONAL_PERIOD_HOURS,
                "missing_hours_in_last_24h": len(missing_24),
                "received_observations": len(obs_df),
            },
        )

    # Check 168h completeness (required for primary ML recursive inference)
    window_168 = [
        forecast_start - timedelta(hours=HISTORY_HOURS - i)
        for i in range(HISTORY_HOURS)
    ]
    missing_168 = [ts for ts in window_168 if ts not in lookup.index]
    if missing_168:
        return obs_df, None

    history_168 = np.array([float(lookup.loc[ts]) for ts in window_168], dtype=float)
    return obs_df, history_168


def _prepare_future_weather(
    req: ForecastRequest,
    tz: ZoneInfo,
) -> pd.DataFrame | None:
    """Validate optional future weather horizon against forecast_start."""
    if req.future_weather is None or len(req.future_weather) == 0:
        return None

    forecast_start = req.forecast_start.astimezone(tz)
    expected_times = [
        forecast_start + timedelta(hours=h) for h in range(req.horizon_hours)
    ]

    wx_rows = [
        {
            "timestamp": wx.timestamp.astimezone(tz),
            "temperature_c": float(wx.temperature_c),
            "humidity_pct": float(wx.humidity_pct) if wx.humidity_pct is not None else np.nan,
        }
        for wx in req.future_weather
    ]
    wx_df = pd.DataFrame(wx_rows).sort_values("timestamp").reset_index(drop=True)

    if len(wx_df) != req.horizon_hours:
        raise ForecastError(
            ForecastErrorCode.INVALID_REQUEST,
            f"future_weather must contain {req.horizon_hours} hourly records when provided, "
            f"got {len(wx_df)}.",
            {"expected_hours": req.horizon_hours, "received_hours": len(wx_df)},
        )

    if list(wx_df["timestamp"]) != expected_times:
        raise ForecastError(
            ForecastErrorCode.INVALID_REQUEST,
            "future_weather timestamps must be contiguous hourly slots starting at forecast_start.",
            {"forecast_start": forecast_start.isoformat()},
        )

    return wx_df


def _default_unknown_location_metadata() -> dict[str, float]:
    """Median geographic coordinates across known locations for unseen facilities."""
    lats = [loc.latitude for loc in LOCATION_REGISTRY.values()]
    lons = [loc.longitude for loc in LOCATION_REGISTRY.values()]
    elevs = [loc.default_elevation_m for loc in LOCATION_REGISTRY.values()]
    return {
        "latitude": float(np.median(lats)),
        "longitude": float(np.median(lons)),
        "elevation_m": float(np.median(elevs)),
    }


def _load_calibration_bundle(
    artifact_dir: Path,
) -> tuple[dict[str, Any], bool]:
    """Load multi-region calibration if present, else fall back to Jaipur calibration."""
    mr_calib_path = artifact_dir / MULTIREGION_CALIBRATION_ARTIFACT_NAME
    sc_calib_path = artifact_dir / CALIBRATION_ARTIFACT_NAME

    if mr_calib_path.exists():
        return load_uncertainty_calibration(mr_calib_path), True
    if sc_calib_path.exists():
        return load_uncertainty_calibration(sc_calib_path), False
    raise FileNotFoundError(
        f"No uncertainty calibration artifact found in {artifact_dir}"
    )


def _load_model_and_metadata(
    artifact_dir: Path,
    prefer_multiregion: bool = True,
) -> tuple[Any, str, tuple[str, ...]]:
    """Load validated multi-region or single-city Random Forest artifact."""
    mr_model_path = artifact_dir / MULTIREGION_MODEL_ARTIFACT_NAME
    mr_meta_path = artifact_dir / MULTIREGION_MODEL_METADATA_NAME
    sc_model_path = artifact_dir / MODEL_ARTIFACT_NAME
    sc_meta_path = artifact_dir / MODEL_METADATA_NAME

    if prefer_multiregion and mr_model_path.exists():
        model_path = mr_model_path
        metadata_path = mr_meta_path
        default_features: tuple[str, ...] = MULTIREGION_FEATURE_COLUMNS
        default_version = f"{MODEL_VERSION}-multiregion"
    elif sc_model_path.exists():
        model_path = sc_model_path
        metadata_path = sc_meta_path
        default_features = FEATURE_COLUMNS
        default_version = MODEL_VERSION
    else:
        raise FileNotFoundError(f"Model artifact not found in {artifact_dir}")

    model = joblib.load(model_path)
    model_version = default_version
    feature_columns = default_features

    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        model_version = str(meta.get("model_version", default_version))
        feature_columns = tuple(meta.get("feature_columns", default_features))

    return model, model_version, feature_columns


def _seasonal_naive_predictions(
    obs_df: pd.DataFrame,
    forecast_start: datetime,
    horizon_hours: int,
    timezone: str,
) -> np.ndarray:
    """Execute Seasonal Naive fallback predictions clipped only at 0 kW."""
    raw = forecast_seasonal_naive(
        recent_observations=obs_df,
        forecast_start=forecast_start,
        horizon_hours=horizon_hours,
        timezone=timezone,
    )
    return np.round(np.maximum(0.0, raw), 3)


def _resolve_artifact_dir(artifact_dir: Path | None) -> Path:
    if artifact_dir is not None:
        return artifact_dir
    env_dir = os.environ.get("ENERGYFORECAST_ARTIFACT_DIR")
    return Path(env_dir) if env_dir else ARTIFACT_DIR


def generate_forecast(
    request: ForecastRequest | dict[str, Any],
    artifact_dir: Path | None = None,
) -> ForecastResponse:
    """Generate a validated 24-hour baseline demand forecast with fallback support.

    Primary execution uses the trained RandomForestRegressor with 168 hours of
    contiguous history and 24 hours of future weather. When future weather is
    absent, ML history is between 24 and 167 hours, or model artifacts are
    unavailable (and ``allow_fallback=True``), the service falls back to the
    calibrated Seasonal Naive forecaster.

    Raises:
        ForecastError: Structured error when validation fails, calibration
            artifacts are missing, or neither ML nor fallback can execute.
    """
    resolved_artifact_dir = _resolve_artifact_dir(artifact_dir)
    req = _parse_request(request)
    tz = _validate_timezone(req.timezone)
    forecast_start = req.forecast_start.astimezone(tz)

    obs_df, history_168 = _prepare_history(req, tz)
    wx_df = _prepare_future_weather(req, tz)

    # Calibration is mandatory: never silently default to 0.0 uncertainty
    try:
        calib, has_multiregion_calib = _load_calibration_bundle(resolved_artifact_dir)
    except (FileNotFoundError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ForecastError(
            ForecastErrorCode.CALIBRATION_UNAVAILABLE,
            f"Uncertainty calibration unavailable: {exc}",
            {"artifact_dir": str(resolved_artifact_dir)},
        ) from exc

    loc_spec = resolve_facility_location(req.facility_id)
    location_id = loc_spec.location_id if loc_spec is not None else None
    location_metadata = (
        {
            "latitude": loc_spec.latitude,
            "longitude": loc_spec.longitude,
            "elevation_m": loc_spec.default_elevation_m,
        }
        if loc_spec is not None
        else _default_unknown_location_metadata()
    )

    ml_margin, _ = resolve_calibration_margin(calib, "ml", location_id=location_id)
    naive_margin, _ = resolve_calibration_margin(
        calib, "seasonal_naive", location_id=location_id
    )
    model_version = str(calib.get("model_version", MODEL_VERSION))

    # Explicit mock mode (never silently entered)
    if req.is_mock:
        preds = _seasonal_naive_predictions(obs_df, forecast_start, req.horizon_hours, req.timezone)
        source = ForecastSource.MOCK
        uncertainty_kw = round(naive_margin, 3)
        model_version = f"{model_version}-mock"
    else:
        can_attempt_ml = (history_168 is not None) and (wx_df is not None)

        if can_attempt_ml:
            try:
                model, loaded_version, feature_columns = _load_model_and_metadata(
                    resolved_artifact_dir,
                    prefer_multiregion=has_multiregion_calib,
                )
                model_version = loaded_version
                raw_preds = recursive_forecast_horizon(
                    model=model,
                    history_baseline_kw=history_168,
                    future_weather_df=wx_df,
                    horizon_hours=req.horizon_hours,
                    feature_columns=feature_columns,
                    location_metadata=location_metadata,
                )
                preds = np.round(np.maximum(0.0, raw_preds), 3)
                source = ForecastSource.ML
                uncertainty_kw = round(ml_margin, 3)
            except (FileNotFoundError, OSError, ValueError) as exc:
                if not req.allow_fallback:
                    raise ForecastError(
                        ForecastErrorCode.MODEL_UNAVAILABLE,
                        f"Primary ML model unavailable: {exc}",
                    ) from exc
                preds = _seasonal_naive_predictions(
                    obs_df, forecast_start, req.horizon_hours, req.timezone
                )
                source = ForecastSource.SEASONAL_NAIVE
                uncertainty_kw = round(naive_margin, 3)
            except Exception as exc:
                if not req.allow_fallback:
                    raise ForecastError(
                        ForecastErrorCode.INFERENCE_FAILED,
                        f"ML inference failed: {exc}",
                    ) from exc
                preds = _seasonal_naive_predictions(
                    obs_df, forecast_start, req.horizon_hours, req.timezone
                )
                source = ForecastSource.SEASONAL_NAIVE
                uncertainty_kw = round(naive_margin, 3)
        else:
            if not req.allow_fallback:
                if wx_df is None:
                    raise ForecastError(
                        ForecastErrorCode.WEATHER_UNAVAILABLE,
                        "Future weather forecast is missing and fallback is disabled.",
                    )
                raise ForecastError(
                    ForecastErrorCode.INSUFFICIENT_HISTORY,
                    f"ML inference requires {HISTORY_HOURS} contiguous hourly observations "
                    "and fallback is disabled.",
                    {"required_ml_hours": HISTORY_HOURS},
                )

            preds = _seasonal_naive_predictions(
                obs_df, forecast_start, req.horizon_hours, req.timezone
            )
            source = ForecastSource.SEASONAL_NAIVE
            uncertainty_kw = round(naive_margin, 3)

    slots = [
        ForecastSlot(
            timestamp=forecast_start + timedelta(hours=h),
            baseline_kw=float(preds[h]),
            uncertainty_kw=uncertainty_kw,
            capacity_kw=float(req.capacity_kw),
        )
        for h in range(req.horizon_hours)
    ]

    return ForecastResponse(
        schema_version=req.schema_version,
        facility_id=req.facility_id,
        forecast_id=str(uuid.uuid4()),
        model_version=model_version,
        forecast_source=source,
        generated_at=datetime.now(tz),
        slot_minutes=req.slot_minutes,
        horizon_hours=req.horizon_hours,
        forecast=slots,
    )
