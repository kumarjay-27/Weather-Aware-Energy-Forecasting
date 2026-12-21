# Weather-Aware Energy Forecasting - ML Pipeline

## Overview

The `ml` package implements FrostGrid's non-controllable baseline electricity demand forecasting, uncertainty calibration, rolling evaluation, and validated inference API. It supports the **Predict** stage of FrostGrid's closed-loop architecture:

`Observe -> Predict -> Optimise -> Act -> Verify -> Replan`

The model predicts **non-controllable baseline demand** (`actual_baseline_kw`) for a 24-hour horizon (`24` contiguous `60`-minute slots) and attaches a calibrated one-sided 95th-percentile uncertainty margin so the downstream optimisation engine can schedule flexible appliances safely within the `60.0 kW` hostel capacity.

## Directory Structure

```text
ml/
├── config.py                  # Central facility, horizon, split, and feature configuration
├── features.py                # Leakage-safe grouped feature pipeline & recursive 24h forecasting
├── baseline.py                # Seasonal Naive (t - 24h) benchmark and operational fallback
├── train.py                   # Chronological 70/15/15 Jaipur & 6-city RandomForestRegressor training
├── uncertainty.py             # One-sided 95th-percentile regional & global residual calibration
├── evaluate.py                # Rolling 24h test, Leave-One-City-Out & sensitivity evaluation
├── schemas.py                 # Pydantic v2 request, response, and error contracts
├── predict.py                 # Production callable `generate_forecast(request)`
├── demo.py                    # End-to-end runnable pipeline demonstration
├── requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Development, plotting, linting, and testing dependencies
├── artifacts/
│   ├── baseline_rf_model.joblib
│   ├── model_metadata.json
│   ├── uncertainty_calibration.json
│   ├── evaluation_report.json
│   ├── multiregion_rf_model.joblib
│   ├── multiregion_model_metadata.json
│   ├── multiregion_uncertainty_calibration.json
│   ├── multiregion_evaluation_report.json
│   └── plots/*.png
└── tests/                     # Automated pytest suite
```

## Installation

Create a Python 3.12 virtual environment and install dependencies from the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows CMD: .venv\Scripts\activate.bat
pip install -r ml/requirements-dev.txt
```

For runtime inference only (excludes pytest, ruff, and matplotlib):

```bash
pip install -r ml/requirements.txt
```

> **Artifacts Note:** Trained models (`ml/artifacts/baseline_rf_model.joblib`, `6.419 MiB`, and `ml/artifacts/multiregion_rf_model.joblib`, `13.378 MiB`), metadata, and calibration artifacts are committed in `ml/artifacts/` so teammates can call `from ml.predict import generate_forecast` immediately after cloning, or regenerate them from scratch using the commands below.

## Terminology & Concept Boundaries

- **Historical weather observations:** Real Open-Meteo reanalysis air temperature and relative humidity (`data/raw/*.csv`).
- **Synthetic electricity demand:** Physically plausible simulated hostel consumption (`actual_baseline_kw`, `actual_flexible_kw`, `actual_total_kw`), not measured building meter data.
- **Forecasted baseline demand:** `baseline_kw` predicted for the next 24 hours by Random Forest (`ml`) or Seasonal Naive (`seasonal_naive`).
- **Flexible appliance demand:** Schedulable deferrable loads (`actual_flexible_kw`), isolated from baseline demand and never double-counted.
- **Unconstrained requested demand:** Unclipped electrical demand requested under extreme ambient conditions (e.g., cold-wave plug-in space heating above `60 kW`).
- **Physically deliverable electricity:** Actual power safely deliverable within the `60.0 kW` contracted facility feeder capacity (`available_capacity_kw = capacity_kw - (baseline_kw + uncertainty_kw)`).

## Reproducible End-to-End Commands

Run all commands from the repository root:

```bash
# 1. Historical weather acquisition (all 6 cities, caching intact files; supports --locations and --force)
python -m data.download_weather

# 2. Single-city & multi-region weather preprocessing
python -m data.prepare_data

# 3. Synthetic electricity demand generation (single-city, 6-city, and 8 scenarios)
python -m simulation.generator
python -m simulation.scenarios

# 4. Single-city Jaipur model training only
python -c "from ml.train import train_and_save_model; train_and_save_model()"

# 5. Multi-region model training (trains both Jaipur baseline and 6-city Random Forest)
python -m ml.train

# 6. Uncertainty calibration (calibrates Jaipur, 6-city regional, and global fallback margins)
python -m ml.uncertainty

# 7. Chronological evaluation, Leave-One-City-Out (Shimla) evaluation, and graph generation
python -m ml.evaluate

# 8. Forecast API execution (single-call inference & end-to-end demo)
python -m ml.demo
```

## Quality, Testing & Coverage Commands

```bash
python -m ruff check ml simulation data
python -m compileall -q ml simulation data
python -m pytest ml/tests -v
python -m pytest ml/tests --cov=ml --cov=simulation --cov=data --cov-report=term-missing
python -m coverage report --omit="ml/tests/*" -m
```

> **Note on Rolling Evaluation:** Evaluation uses overlapping 24-hour rolling forecast origins (`stride_hours=6` for Jaipur, `stride_hours=12` for 6-city). Overlapping horizons share consecutive hours and are **not** statistically independent observations. WAPE (`sum(|actual - pred|) / sum(|actual|)`) is Weighted Absolute Percentage Error, a continuous error ratio rather than classification accuracy.

## Model Performance Summary (Jaipur Baseline Test Split: 654 Rolling 24h Origins, 15,696 Slots)

> **Conditional Weather Note:** Primary evaluation uses realised Open-Meteo historical weather over each 24-hour horizon (`conditional_on_perfect_weather_information: true`). Weather forecast error sensitivity is documented in [MODEL_CARD.md](MODEL_CARD.md).

| Metric | Random Forest (24h Recursive) | Seasonal Naive (`t - 24h`) |
|---|---:|---:|
| MAE (kW) | **1.2427** | 2.0896 |
| RMSE (kW) | **1.6995** | 2.8512 |
| WAPE | **0.0629** | 0.1057 |
| Mean Bias (kW) | 0.0316 | -0.0010 |
| Winter MAE (kW) | **1.1472** | 2.1654 |
| High-Demand MAE (>= 85th pct) | **1.6393** | 2.4371 |
| Peak Underprediction Mean (kW) | **1.6662** | 1.9614 |
| Calibrated 95% Margin (kW) | **2.6766** | 5.6228 |
| Empirical Test Coverage | **96.46%** | 97.79% |

## Artifact Footprint & Runtime

- Jaipur baseline model (`ml/artifacts/baseline_rf_model.joblib`): **6.419 MiB** (`6,731,257 bytes`), training `9.68 s`
- Multi-region 6-city model (`ml/artifacts/multiregion_rf_model.joblib`): **13.378 MiB** (`14,028,225 bytes`), training `56.96 s` (`109,464` supervised rows), single 24h inference latency `342.8 ms`, tracemalloc peak `223.58 MiB`

## Multi-Region Performance Summary (6 Cities, 47,088 Test Slots)

- **Overall Multi-Region RF:** MAE **`1.2657 kW`**, RMSE **`1.7730 kW`**, WAPE **`0.0550`**, Global Coverage **`96.53%`**, Regional Pooled Coverage **`96.08%`** (vs. Seasonal Naive MAE `2.3402 kW`, ~`45.9%` overall MAE reduction, ~`58.2%` winter MAE reduction, ~`64.8%` peak-load MAE reduction)
- **Jaipur Comparison (7,848 Test Slots):** Multi-Region RF MAE **`1.1927 kW`** vs. Jaipur-Only RF **`1.2409 kW`** vs. Seasonal Naive `2.0905 kW`
- **Unseen-Location Evaluation (`shimla` held out from training & calibration):** LOCO-RF MAE **`1.4920 kW`**, Coverage **`95.31%`** (vs. Seasonal Naive MAE `2.6476 kW`)

## Related Documentation

- [INTEGRATION.md](INTEGRATION.md) — Backend & optimisation integration contract, JSON payloads, and error codes
- [MODEL_CARD.md](MODEL_CARD.md) — Model provenance, assumptions, and limitations
- [simulation/README.md](../simulation/README.md) — Hostel demand simulation methodology
- [data/README.md](../data/README.md) — Weather data acquisition and preprocessing
