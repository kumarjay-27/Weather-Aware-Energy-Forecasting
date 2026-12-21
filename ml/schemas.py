"""Pydantic v2 request, response, and error schemas for FrostGrid forecasting."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ml.config import (
    FACILITY_CAPACITY_KW,
    HORIZON_HOURS,
    SCHEMA_VERSION,
    SLOT_MINUTES,
)


class ForecastSource(StrEnum):
    """Origin of generated baseline forecast values."""

    ML = "ml"
    SEASONAL_NAIVE = "seasonal_naive"
    MOCK = "mock"


class ForecastErrorCode(StrEnum):
    """Structured error codes exposed to backend callers."""

    INVALID_REQUEST = "INVALID_REQUEST"
    UNSUPPORTED_SCHEMA = "UNSUPPORTED_SCHEMA"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    WEATHER_UNAVAILABLE = "WEATHER_UNAVAILABLE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    CALIBRATION_UNAVAILABLE = "CALIBRATION_UNAVAILABLE"
    INFERENCE_FAILED = "INFERENCE_FAILED"


class HistoricalObservation(BaseModel):
    """Single historical hourly baseline demand observation."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    actual_baseline_kw: float

    @field_validator("timestamp")
    @classmethod
    def _require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Observation timestamp must be timezone-aware")
        return value

    @field_validator("actual_baseline_kw")
    @classmethod
    def _validate_demand(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("actual_baseline_kw must be finite (not NaN/Inf)")
        if value < 0.0:
            raise ValueError("actual_baseline_kw must be non-negative")
        return float(value)


class FutureWeatherRecord(BaseModel):
    """Hourly weather forecast point for a future horizon slot."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    temperature_c: float
    humidity_pct: float | None = None

    @field_validator("timestamp")
    @classmethod
    def _require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Future weather timestamp must be timezone-aware")
        return value

    @field_validator("temperature_c")
    @classmethod
    def _validate_temperature(cls, value: float) -> float:
        if not math.isfinite(value) or not (-60.0 <= value <= 65.0):
            raise ValueError("temperature_c must be finite and within [-60, 65] C")
        return float(value)

    @field_validator("humidity_pct")
    @classmethod
    def _validate_humidity(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value) or not (0.0 <= value <= 100.0):
            raise ValueError("humidity_pct must be finite and within [0, 100]")
        return float(value)


class ForecastRequest(BaseModel):
    """Validated forecasting API request payload."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    facility_id: str = Field(min_length=1, max_length=64)
    forecast_start: datetime
    timezone: str = Field(default="Asia/Kolkata", min_length=1)
    slot_minutes: int = Field(default=SLOT_MINUTES)
    horizon_hours: int = Field(default=HORIZON_HOURS)
    capacity_kw: float = Field(default=FACILITY_CAPACITY_KW)
    recent_observations: list[HistoricalObservation] = Field(min_length=1)
    future_weather: list[FutureWeatherRecord] | None = None
    allow_fallback: bool = Field(default=True)
    is_mock: bool = Field(default=False)

    @field_validator("forecast_start")
    @classmethod
    def _require_tz_forecast_start(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("forecast_start must be timezone-aware")
        return value

    @field_validator("capacity_kw")
    @classmethod
    def _validate_capacity(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("capacity_kw must be finite and strictly positive")
        return float(value)

    @field_validator("slot_minutes")
    @classmethod
    def _validate_slot_minutes(cls, value: int) -> int:
        if value != SLOT_MINUTES:
            raise ValueError(f"Only {SLOT_MINUTES}-minute slots are supported, got {value}")
        return value

    @field_validator("horizon_hours")
    @classmethod
    def _validate_horizon_hours(cls, value: int) -> int:
        if value != HORIZON_HOURS:
            raise ValueError(f"Only {HORIZON_HOURS}-hour horizon is supported, got {value}")
        return value

    @model_validator(mode="after")
    def _check_duplicate_timestamps(self) -> ForecastRequest:
        obs_ts = [obs.timestamp for obs in self.recent_observations]
        if len(obs_ts) != len(set(obs_ts)):
            raise ValueError("Duplicate timestamps found in recent_observations")
        if self.future_weather is not None:
            wx_ts = [wx.timestamp for wx in self.future_weather]
            if len(wx_ts) != len(set(wx_ts)):
                raise ValueError("Duplicate timestamps found in future_weather")
        return self


class ForecastSlot(BaseModel):
    """Single hourly baseline forecast slot consumed by the optimisation engine."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    baseline_kw: float = Field(ge=0.0)
    uncertainty_kw: float = Field(ge=0.0)
    capacity_kw: float = Field(gt=0.0)


class ForecastResponse(BaseModel):
    """Validated 24-hour forecast response."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    facility_id: str
    forecast_id: str
    model_version: str
    forecast_source: ForecastSource
    generated_at: datetime
    slot_minutes: int
    horizon_hours: int
    forecast: list[ForecastSlot] = Field(min_length=HORIZON_HOURS, max_length=HORIZON_HOURS)


class ForecastErrorResponse(BaseModel):
    """Structured error payload returned when forecasting cannot proceed."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    error_code: ForecastErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ForecastError(Exception):
    """Structured exception raised by ``generate_forecast`` on unrecoverable errors."""

    def __init__(
        self,
        code: ForecastErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code.value}] {message}")
        self.code = code
        self.message = message
        self.details = details or {}

    def to_response(self) -> ForecastErrorResponse:
        """Convert this exception into a Pydantic ``ForecastErrorResponse``."""
        return ForecastErrorResponse(
            error_code=self.code,
            message=self.message,
            details=self.details,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize error details to a JSON-compatible dictionary."""
        return self.to_response().model_dump(mode="json")
