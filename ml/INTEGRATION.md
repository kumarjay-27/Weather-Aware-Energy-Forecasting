# Local Forecasting and Inference Guide

## Runtime Environment & Deployment Artifacts

- **Required Python Version:** `3.12` (verified on `3.12.6`)
- **Runtime Dependencies (`ml/requirements.txt`):** `numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`, `joblib==1.6.0`, `pydantic==2.14.4`, `requests==2.34.2`, `tzdata==2026.6` (note: `ml.predict` requires no training or dev libraries)
- **Required Production Artifacts (`ml/artifacts/` or `$ENERGYFORECAST_ARTIFACT_DIR`):**
  - Primary multi-region model: `ml/artifacts/multiregion_rf_model.joblib` (`13.378 MiB`), `ml/artifacts/multiregion_model_metadata.json`
  - Primary regional/global calibration: `ml/artifacts/multiregion_uncertainty_calibration.json`
  - Preserved Jaipur-only fallback artifacts (optional): `ml/artifacts/baseline_rf_model.joblib` (`6.419 MiB`), `ml/artifacts/model_metadata.json`, `ml/artifacts/uncertainty_calibration.json`
- **Verified Sample Fixtures (actual generated `cold_wave` payloads):**
  - [sample_forecast_request.json](tests/fixtures/sample_forecast_request.json) (`168` observations + `24` future weather records)
  - [sample_forecast_response.json](tests/fixtures/sample_forecast_response.json) (`model_version: "1.0.0-multiregion"`, `forecast_source: "ml"`, slot 0 `baseline_kw: 25.792`, `uncertainty_kw: 2.445`)

## Callable Entry Point

Import and invoke `generate_forecast` directly from Python without notebooks or manual CSV manipulation:

```python
from ml.predict import generate_forecast
from ml.schemas import ForecastError

try:
    response = generate_forecast(request_payload)
    response_dict = response.model_dump(mode="json")
except ForecastError as exc:
    error_dict = exc.to_dict()
```

`request_payload` may be either a validated `ml.schemas.ForecastRequest` instance or a JSON-decoded Python `dict`.

## Input Requirements (`ForecastRequest`)

- `schema_version`: `"1.0"`
- `facility_id`: Non-empty identifier (e.g. `"hostel-01"`)
- `forecast_start`: Timezone-aware ISO 8601 datetime (e.g. `"2025-01-15T00:00:00+05:30"`)
- `timezone`: IANA timezone string (default `"Asia/Kolkata"`)
- `slot_minutes`: `60`
- `horizon_hours`: `24`
- `capacity_kw`: Strictly positive finite facility limit (default `60.0`)
- `recent_observations`: List of `{timestamp, actual_baseline_kw}` strictly preceding `forecast_start`
  - **168 complete preceding hours** enable primary Random Forest (`ml`) inference
  - **24–167 complete preceding hours** automatically fall back to `seasonal_naive` (when `allow_fallback=True`)
  - **< 24 preceding hours** fail with `INSUFFICIENT_HISTORY`
- `future_weather`: Optional list of 24 contiguous hourly `{timestamp, temperature_c, humidity_pct?}` starting at `forecast_start`. When `null`/omitted and `allow_fallback=True`, inference falls back to `seasonal_naive`. If `humidity_pct` is omitted (`null`) inside individual weather records, inference defaults it to `50.0%` (which can shift summer peak predictions by up to ~`1.5 kW` when actual humidity is low, e.g. `14%–38%`).
- `allow_fallback`: Boolean (default `true`)
- `is_mock`: Boolean (default `false`); must be `true` to emit `forecast_source="mock"`

### Sample Request JSON

```json
{
  "schema_version": "1.0",
  "facility_id": "hostel-01",
  "forecast_start": "2025-01-15T00:00:00+05:30",
  "timezone": "Asia/Kolkata",
  "slot_minutes": 60,
  "horizon_hours": 24,
  "capacity_kw": 60.0,
  "recent_observations": [
    {
      "timestamp": "2025-01-08T00:00:00+05:30",
      "actual_baseline_kw": 19.42
    }
  ],
  "future_weather": [
    {
      "timestamp": "2025-01-15T00:00:00+05:30",
      "temperature_c": 9.8,
      "humidity_pct": 72.0
    }
  ]
}
```
*(In production, `recent_observations` contains 168 hourly entries for ML inference or >= 24 for fallback, and `future_weather` contains 24 contiguous hourly entries.)*

## Output Contract (`ForecastResponse`)

Returns exactly **24 chronological, contiguous hourly slots** without clipping predictions above `capacity_kw`:

```json
{
  "schema_version": "1.0",
  "facility_id": "hostel-01",
  "forecast_id": "8a4f2c90-7b31-4f88-9a21-3d7a10d5d4e2",
  "model_version": "1.0.0",
  "forecast_source": "ml",
  "generated_at": "2025-01-14T23:55:00+05:30",
  "slot_minutes": 60,
  "horizon_hours": 24,
  "forecast": [
    {
      "timestamp": "2025-01-15T00:00:00+05:30",
      "baseline_kw": 21.845,
      "uncertainty_kw": 2.677,
      "capacity_kw": 60.0
    }
  ]
}
```

### Downstream Optimisation Calculations

For each slot in `response.forecast`, the optimisation engine computes:

```python
safe_baseline_kw = slot.baseline_kw + slot.uncertainty_kw
available_capacity_kw = slot.capacity_kw - safe_baseline_kw
```

**Important:** Do **not** clip negative `available_capacity_kw` to `0.0`. Negative `available_capacity_kw` signals an infeasible or overloaded slot where even zero flexible load exceeds capacity after uncertainty margin.

### Solver-Independent MILP Integration (SciPy `milp` / HiGHS)

The ML subsystem has **zero dependency on Google OR-Tools** and produces solver-agnostic JSON contracts (`ForecastResponse`). When the optimisation service uses `scipy.optimize.milp` (HiGHS), each slot `t` enforces:

$$\sum_{i \in \text{Appliances}} P_i \cdot u_{i,t} \le \text{available\_capacity\_kw}_t = \text{capacity\_kw}_t - (\text{baseline\_kw}_t + \text{uncertainty\_kw}_t)$$

Because `available_capacity_kw` is never clipped to zero, slots with `available_capacity_kw < 0` explicitly reveal baseline infeasibility/overload so the optimiser can defer interruptible loads, surface capacity violations, or trigger replanning rather than silently assuming `0 kW` headroom. Essential loads (`essential`, `lighting`, `networking`, `refrigeration`) are already included in `baseline_kw` and are never duplicated in flexible appliance requests.

## Fallback & Error Behaviour

| Condition | `allow_fallback=True` | `allow_fallback=False` |
|---|---|---|
| `future_weather` missing/empty (with >= 24h history) | `forecast_source = "seasonal_naive"` | `WEATHER_UNAVAILABLE` |
| 24–167h history (with weather) | `forecast_source = "seasonal_naive"` | `INSUFFICIENT_HISTORY` |
| Model artifact missing/unreadable (with >= 24h history) | `forecast_source = "seasonal_naive"` | `MODEL_UNAVAILABLE` |
| < 24h history (or gap in last 24h) | `INSUFFICIENT_HISTORY` | `INSUFFICIENT_HISTORY` |
| Missing/corrupted calibration artifact | `CALIBRATION_UNAVAILABLE` | `CALIBRATION_UNAVAILABLE` |
| `schema_version != "1.0"` | `UNSUPPORTED_SCHEMA` | `UNSUPPORTED_SCHEMA` |
| NaN, Inf, negative demand, duplicate TS, bad capacity | `INVALID_REQUEST` | `INVALID_REQUEST` |

### Sample Error JSON

```json
{
  "schema_version": "1.0",
  "error_code": "INSUFFICIENT_HISTORY",
  "message": "At least 24 complete preceding hourly observations are required immediately before forecast_start.",
  "details": {
    "required_minimum_hours": 24,
    "missing_hours_in_last_24h": 12,
    "received_observations": 12
  }
}
```

## Facility Registry & Multi-Region Resolution

`generate_forecast(request)` preserves the exact `1.0` request contract without mandatory new fields. It resolves `facility_id` via `data/locations.py` (`resolve_facility_location`):

| `facility_id` | Location | Regional ML Margin (kW) | Calibration Scope |
|---|---|---:|---|
| `hostel-01` (preserved default) | Jaipur (`26.9124, 75.7873`) | `+2.445` | `regional` |
| `hostel-delhi-01` | New Delhi (`28.6139, 77.2090`) | `+3.607` | `regional` |
| `hostel-shimla-01` | Shimla (`31.1048, 77.1734`) | `+2.700` | `regional` |
| `hostel-srinagar-01` | Srinagar (`34.0837, 74.7973`) | `+2.975` | `regional` |
| `hostel-mumbai-01` | Mumbai (`19.0760, 72.8777`) | `+3.060` | `regional` |
| `hostel-bengaluru-01` | Bengaluru (`12.9716, 77.5946`) | `+1.987` | `regional` |
| Any unseen/unknown `facility_id` | Median registry coordinates | `+3.607` (`ml`) / `+6.444` (`seasonal_naive`) | `global_fallback` |

## Local Inference Environment

The forecasting interface runs independently using Python 3.12 and the runtime dependencies specified in `ml/requirements.txt`.

### Model Artifacts

By default, trained models, metadata and uncertainty calibration files are loaded from `ml/artifacts/`.

The inference interface does not require model retraining or development-only dependencies.

### Running a Forecast

```python
import json
from pathlib import Path
from ml.predict import generate_forecast

request = json.loads(
    Path("ml/tests/fixtures/sample_forecast_request.json")
    .read_text(encoding="utf-8")
)

response = generate_forecast(request)
print(response.model_dump_json(indent=2))
```

### Artifact Security

Only load trusted Joblib model artifacts. Serialized Python models may execute arbitrary code during deserialization.

### Environment Verification

Local inference, schema validation, fallback behaviour and automated testing have been verified on Windows using Python 3.12.6. Linux and macOS execution have not been independently verified.   
