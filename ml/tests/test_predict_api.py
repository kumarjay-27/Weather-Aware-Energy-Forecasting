"""Automated tests for FrostGrid forecasting API, validation, fallbacks, and scenarios."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ml.config import ARTIFACT_DIR, HORIZON_HOURS, SCHEMA_VERSION
from ml.predict import generate_forecast
from ml.schemas import (
    ForecastError,
    ForecastErrorCode,
    ForecastRequest,
    ForecastSource,
)
from simulation.scenarios import generate_scenario


def _scenario_request(scenario_name: str, **overrides: object) -> dict:
    sc = generate_scenario(scenario_name)
    payload: dict = {
        "schema_version": SCHEMA_VERSION,
        "facility_id": "hostel-01",
        "forecast_start": sc.forecast_start,
        "timezone": "Asia/Kolkata",
        "slot_minutes": 60,
        "horizon_hours": HORIZON_HOURS,
        "capacity_kw": 60.0,
        "recent_observations": sc.recent_observations,
        "future_weather": sc.future_weather,
    }
    payload.update(overrides)
    return payload


def test_ml_forecast_generation_and_json_serialization() -> None:
    """Verify full 24h ML forecast generation, slot continuity, and JSON serialization."""
    req = _scenario_request("normal_winter_day")
    resp = generate_forecast(req)

    assert resp.forecast_source == ForecastSource.ML
    assert resp.horizon_hours == HORIZON_HOURS
    assert len(resp.forecast) == HORIZON_HOURS

    for idx, slot in enumerate(resp.forecast):
        assert slot.timestamp.tzinfo is not None
        assert slot.baseline_kw >= 0.0
        assert slot.uncertainty_kw > 0.0
        assert slot.capacity_kw == 60.0
        if idx > 0:
            diff_sec = (slot.timestamp - resp.forecast[idx - 1].timestamp).total_seconds()
            assert diff_sec == 3600.0

    # Verify clean JSON round-trip
    raw_json = resp.model_dump_json()
    parsed = json.loads(raw_json)
    assert parsed["forecast_source"] == "ml"
    assert len(parsed["forecast"]) == 24


def test_missing_weather_fallback() -> None:
    """Missing future_weather falls back to calibrated Seasonal Naive."""
    req = _scenario_request("missing_weather_forecast")
    resp = generate_forecast(req)
    assert resp.forecast_source == ForecastSource.SEASONAL_NAIVE
    assert len(resp.forecast) == HORIZON_HOURS
    assert all(slot.uncertainty_kw > 0.0 for slot in resp.forecast)

    # Disabling fallback raises structured WEATHER_UNAVAILABLE
    req_no_fb = _scenario_request("missing_weather_forecast", allow_fallback=False)
    with pytest.raises(ForecastError) as exc_info:
        generate_forecast(req_no_fb)
    assert exc_info.value.code == ForecastErrorCode.WEATHER_UNAVAILABLE


def test_insufficient_history_fallback_and_hard_failure() -> None:
    """48h history falls back to Seasonal Naive; <24h history raises INSUFFICIENT_HISTORY."""
    req = _scenario_request("insufficient_historical_observations")
    resp = generate_forecast(req)
    assert resp.forecast_source == ForecastSource.SEASONAL_NAIVE
    assert len(resp.forecast) == HORIZON_HOURS

    # Less than 24h cannot even run seasonal naive
    req_too_short = _scenario_request("insufficient_historical_observations")
    req_too_short["recent_observations"] = req_too_short["recent_observations"][-12:]
    with pytest.raises(ForecastError) as exc_info:
        generate_forecast(req_too_short)
    assert exc_info.value.code == ForecastErrorCode.INSUFFICIENT_HISTORY


def test_missing_model_and_missing_calibration_handling(tmp_path: Path) -> None:
    """Verify missing model triggers fallback while missing calibration raises error."""
    # Copy calibration only (no model) into tmp_path
    shutil.copy(
        ARTIFACT_DIR / "uncertainty_calibration.json",
        tmp_path / "uncertainty_calibration.json",
    )

    req = _scenario_request("normal_winter_day")
    resp = generate_forecast(req, artifact_dir=tmp_path)
    assert resp.forecast_source == ForecastSource.SEASONAL_NAIVE

    req_no_fb = _scenario_request("normal_winter_day", allow_fallback=False)
    with pytest.raises(ForecastError) as exc_info:
        generate_forecast(req_no_fb, artifact_dir=tmp_path)
    assert exc_info.value.code == ForecastErrorCode.MODEL_UNAVAILABLE

    # Missing calibration must NEVER silently default to zero uncertainty
    empty_dir = tmp_path / "empty_artifacts"
    empty_dir.mkdir()
    with pytest.raises(ForecastError) as exc_calib:
        generate_forecast(req, artifact_dir=empty_dir)
    assert exc_calib.value.code == ForecastErrorCode.CALIBRATION_UNAVAILABLE


def test_invalid_request_rejections() -> None:
    """Verify structured error codes for malformed/invalid inputs."""
    # Unsupported schema
    with pytest.raises(ForecastError) as exc_schema:
        generate_forecast(_scenario_request("normal_winter_day", schema_version="9.9"))
    assert exc_schema.value.code == ForecastErrorCode.UNSUPPORTED_SCHEMA
    assert exc_schema.value.to_dict()["error_code"] == "UNSUPPORTED_SCHEMA"

    # Negative demand
    bad_neg = _scenario_request("normal_winter_day")
    bad_neg["recent_observations"][0]["actual_baseline_kw"] = -5.0
    with pytest.raises(ForecastError) as exc_neg:
        generate_forecast(bad_neg)
    assert exc_neg.value.code == ForecastErrorCode.INVALID_REQUEST

    # NaN demand
    bad_nan = _scenario_request("normal_winter_day")
    bad_nan["recent_observations"][0]["actual_baseline_kw"] = float("nan")
    with pytest.raises(ForecastError) as exc_nan:
        generate_forecast(bad_nan)
    assert exc_nan.value.code == ForecastErrorCode.INVALID_REQUEST

    # Duplicate timestamps
    bad_dup = _scenario_request("normal_winter_day")
    bad_dup["recent_observations"][1]["timestamp"] = bad_dup["recent_observations"][0]["timestamp"]
    with pytest.raises(ForecastError) as exc_dup:
        generate_forecast(bad_dup)
    assert exc_dup.value.code == ForecastErrorCode.INVALID_REQUEST

    # Invalid capacity
    with pytest.raises(ForecastError) as exc_cap:
        generate_forecast(_scenario_request("normal_winter_day", capacity_kw=0.0))
    assert exc_cap.value.code == ForecastErrorCode.INVALID_REQUEST

    # Naive timestamp
    bad_tz = _scenario_request("normal_winter_day")
    bad_tz["forecast_start"] = "2025-01-15T00:00:00"
    with pytest.raises(ForecastError) as exc_tz:
        generate_forecast(bad_tz)
    assert exc_tz.value.code == ForecastErrorCode.INVALID_REQUEST


def test_operational_scenarios_and_overload_preservation() -> None:
    """Verify cold-wave, near-capacity, overload, summer, and explicit mock scenarios."""
    cold_resp = generate_forecast(_scenario_request("cold_wave"))
    assert max(s.baseline_kw for s in cold_resp.forecast) > 40.0

    near_resp = generate_forecast(_scenario_request("near_capacity_demand"))
    assert max(s.baseline_kw for s in near_resp.forecast) > 40.0

    summer_resp = generate_forecast(_scenario_request("summer_peak_demand"))
    assert max(s.baseline_kw for s in summer_resp.forecast) > 40.0

    # Overload preservation: predictions exceeding capacity_kw must NOT be clipped
    overload_req = _scenario_request("baseline_overload", capacity_kw=40.0)
    overload_resp = generate_forecast(overload_req)
    assert any(s.baseline_kw > s.capacity_kw for s in overload_resp.forecast)

    # Explicit mock mode
    mock_resp = generate_forecast(_scenario_request("normal_winter_day", is_mock=True))
    assert mock_resp.forecast_source == ForecastSource.MOCK


def test_exact_24h_boundary_and_pydantic_request_object() -> None:
    """Verify exact 24h fallback works, 23h fails, and ForecastRequest input works."""
    req_24 = _scenario_request("normal_winter_day")
    req_24["recent_observations"] = req_24["recent_observations"][-24:]
    resp_24 = generate_forecast(ForecastRequest.model_validate(req_24))
    assert resp_24.forecast_source == ForecastSource.SEASONAL_NAIVE
    assert len(resp_24.forecast) == HORIZON_HOURS

    req_48_no_fb = _scenario_request(
        "insufficient_historical_observations", allow_fallback=False
    )
    with pytest.raises(ForecastError) as exc_48:
        generate_forecast(req_48_no_fb)
    assert exc_48.value.code == ForecastErrorCode.INSUFFICIENT_HISTORY

    req_23 = _scenario_request("normal_winter_day")
    req_23["recent_observations"] = req_23["recent_observations"][-23:]
    with pytest.raises(ForecastError) as exc_23:
        generate_forecast(req_23)
    assert exc_23.value.code == ForecastErrorCode.INSUFFICIENT_HISTORY


def test_additional_validation_and_inference_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid timezone, future leakage, weather gaps, bad types, and INFERENCE_FAILED."""
    # Invalid request type
    with pytest.raises(ForecastError) as exc_type:
        generate_forecast("not-a-request")  # type: ignore[arg-type]
    assert exc_type.value.code == ForecastErrorCode.INVALID_REQUEST

    # Invalid timezone string
    with pytest.raises(ForecastError) as exc_tz:
        generate_forecast(_scenario_request("normal_winter_day", timezone="Mars/Olympus"))
    assert exc_tz.value.code == ForecastErrorCode.INVALID_REQUEST

    # Future observation leakage (>= forecast_start)
    req_leak = _scenario_request("normal_winter_day")
    req_leak["recent_observations"][-1]["timestamp"] = req_leak["forecast_start"]
    with pytest.raises(ForecastError) as exc_leak:
        generate_forecast(req_leak)
    assert exc_leak.value.code == ForecastErrorCode.INVALID_REQUEST

    # Partial future weather (< 24 slots) and misaligned timestamps
    req_partial_wx = _scenario_request("normal_winter_day")
    req_partial_wx["future_weather"] = req_partial_wx["future_weather"][:12]
    with pytest.raises(ForecastError) as exc_wx_len:
        generate_forecast(req_partial_wx)
    assert exc_wx_len.value.code == ForecastErrorCode.INVALID_REQUEST

    req_shifted_wx = _scenario_request("normal_winter_day")
    req_shifted_wx["future_weather"][0]["timestamp"] = "2025-01-14T23:00:00+05:30"
    with pytest.raises(ForecastError) as exc_wx_ts:
        generate_forecast(req_shifted_wx)
    assert exc_wx_ts.value.code == ForecastErrorCode.INVALID_REQUEST

    # Bad slot_minutes, horizon_hours, duplicate future_weather, out-of-range humidity/temp
    for bad_kw in (
        {"slot_minutes": 30},
        {"horizon_hours": 12},
    ):
        with pytest.raises(ForecastError) as exc_cfg:
            generate_forecast(_scenario_request("normal_winter_day", **bad_kw))
        assert exc_cfg.value.code == ForecastErrorCode.INVALID_REQUEST

    req_dup_wx = _scenario_request("normal_winter_day")
    req_dup_wx["future_weather"][1]["timestamp"] = req_dup_wx["future_weather"][0]["timestamp"]
    with pytest.raises(ForecastError) as exc_dup_wx:
        generate_forecast(req_dup_wx)
    assert exc_dup_wx.value.code == ForecastErrorCode.INVALID_REQUEST

    req_bad_hum = _scenario_request("normal_winter_day")
    req_bad_hum["future_weather"][0]["humidity_pct"] = 120.0
    with pytest.raises(ForecastError) as exc_hum:
        generate_forecast(req_bad_hum)
    assert exc_hum.value.code == ForecastErrorCode.INVALID_REQUEST

    # Runtime exception during ML inference
    from ml import predict as predict_mod

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(predict_mod, "recursive_forecast_horizon", _boom)

    resp_fb = generate_forecast(_scenario_request("normal_winter_day"))
    assert resp_fb.forecast_source == ForecastSource.SEASONAL_NAIVE

    with pytest.raises(ForecastError) as exc_inf:
        generate_forecast(_scenario_request("normal_winter_day", allow_fallback=False))
    assert exc_inf.value.code == ForecastErrorCode.INFERENCE_FAILED


def test_missing_humidity_defaults_cleanly_at_inference() -> None:
    """Verify optional humidity_pct=None runs cleanly without raising errors."""
    req = _scenario_request("summer_peak_demand")
    for wx in req["future_weather"]:
        wx["humidity_pct"] = None
    resp = generate_forecast(req)
    assert resp.forecast_source == ForecastSource.ML
    assert len(resp.forecast) == HORIZON_HOURS
    assert all(slot.baseline_kw >= 0.0 for slot in resp.forecast)


def test_env_artifact_dir_and_zero_training_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ENERGYFORECAST_ARTIFACT_DIR override and zero training/dev imports on ml.predict."""
    import subprocess
    import sys

    shutil.copy(
        ARTIFACT_DIR / "uncertainty_calibration.json",
        tmp_path / "uncertainty_calibration.json",
    )
    monkeypatch.setenv("ENERGYFORECAST_ARTIFACT_DIR", str(tmp_path))

    resp = generate_forecast(_scenario_request("normal_winter_day"))
    assert resp.forecast_source == ForecastSource.SEASONAL_NAIVE

    # Importing ml.predict must not import training, simulation, dev, or HTTP packages
    check_code = (
        "import sys; sys.modules['psutil'] = None; import ml.predict; "
        "bad = [m for m in ('ml.train', 'simulation', 'matplotlib', 'pytest', 'ruff', 'requests') if m in sys.modules]; "
        "assert not bad, f'Unexpected imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_committed_sample_fixtures_are_valid_and_reproducible() -> None:
    """Verify sample request/response JSON fixtures validate and reproduce predictions."""
    fixtures_dir = Path(__file__).parent / "fixtures"
    req_data = json.loads(
        (fixtures_dir / "sample_forecast_request.json").read_text(encoding="utf-8")
    )
    expected_resp = json.loads(
        (fixtures_dir / "sample_forecast_response.json").read_text(encoding="utf-8")
    )

    live_resp = generate_forecast(req_data).model_dump(mode="json")
    assert live_resp["forecast_source"] == expected_resp["forecast_source"]
    assert live_resp["model_version"] == expected_resp["model_version"]
    assert live_resp["forecast"] == expected_resp["forecast"]
