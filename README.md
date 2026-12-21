# Weather-Aware Energy Forecasting

A multi-region machine learning framework for short-term electricity demand forecasting using historical weather information, temporal demand patterns, recursive prediction and uncertainty calibration.

## Overview

Electricity demand varies significantly with weather conditions, occupancy patterns and appliance usage. Conventional forecasting approaches may struggle to capture nonlinear demand fluctuations and unexpected peak-load conditions.

This project implements a reproducible machine learning pipeline that predicts non-controllable electricity demand for the next 24 hours and estimates calibrated upper uncertainty margins to support capacity-risk assessment.

## Key Features

- 24-hour recursive electricity demand forecasting
- Multi-region Random Forest regression
- Historical weather data acquisition and preprocessing
- Reproducible synthetic electricity demand simulation
- Leakage-safe temporal feature engineering
- Regional and global uncertainty calibration
- Seasonal Naive forecasting benchmark and fallback
- Leave-One-City-Out generalisation evaluation
- Peak-load and overload-risk assessment
- Validated JSON-compatible inference interface
- Automated testing and reproducibility checks

## System Architecture

```mermaid
flowchart TD
    A[Historical Weather Data] --> B[Data Preprocessing]
    B --> C[Synthetic Demand Simulation]
    C --> D[Feature Engineering]
    D --> E[Chronological Data Splitting]
    E --> F[Random Forest Training]
    F --> G[Uncertainty Calibration]
    G --> H[Model Evaluation]
    H --> I[Saved Model Artifacts]
    I --> J[24-Hour Recursive Inference]
    J --> K[Demand Forecast and Risk Assessment]
```

## Dataset

The project uses historical weather data from Open-Meteo covering January 2023 to December 2025.

| Dataset property | Value |
|---|---|
| Historical period | 2023–2025 |
| Temporal resolution | Hourly |
| Geographic coverage | 6 Indian cities |
| Records per city | 26,304 |
| Total multi-region records | 157,824 |
| Forecast horizon | 24 hours |
| Electricity demand source | Synthetic simulation |

### Supported Locations

- Jaipur
- New Delhi
- Shimla
- Srinagar
- Mumbai
- Bengaluru

**Important:** Historical weather data originates from real reanalysis products. Electricity demand is synthetically generated and does not represent measured building electricity consumption.

## Machine Learning Methodology

### Feature Engineering

The forecasting pipeline incorporates:

- Temperature and relative humidity
- Heating and cooling degree features
- Calendar and cyclical temporal encodings
- Historical demand lags at 1, 24, 48 and 168 hours
- Shifted rolling means and standard deviations
- Geographic coordinates and elevation for multi-region forecasting

The single-region model uses 24 features, while the multi-region model uses 27 features.

### Model Training

Random Forest regression captures nonlinear relationships between weather conditions, temporal behaviour and electricity demand.

The dataset is divided chronologically into training, validation and testing subsets using a 70/15/15 split. Validation data is further separated for model selection and uncertainty calibration.

Recursive forecasting uses previously predicted values instead of actual future demand, preventing target leakage during inference.

### Uncertainty Calibration

One-sided residual quantile calibration estimates an upper uncertainty margin for each predicted demand value.

```text
Upper Demand Estimate = Predicted Demand + Uncertainty Margin

Available Capacity = Facility Capacity - Upper Demand Estimate
```

Negative available capacity is preserved to identify potential overload conditions.

## Evaluation Results

### Single-Region Forecasting

| Metric | Random Forest | Seasonal Naive |
|---|---:|---:|
| MAE | 1.2427 kW | 2.0896 kW |
| RMSE | 1.6995 kW | 2.8512 kW |
| WAPE | 6.29% | 10.57% |
| Winter MAE | 1.1472 kW | 2.1654 kW |

Random Forest achieved a 40.53% reduction in mean absolute error compared with the Seasonal Naive benchmark.

### Multi-Region Forecasting

| Metric | Random Forest | Seasonal Naive |
|---|---:|---:|
| MAE | 1.2657 kW | 2.3402 kW |
| RMSE | 1.7730 kW | 3.3899 kW |
| WAPE | 5.50% | 10.16% |
| Winter MAE | 1.2718 kW | 3.0437 kW |

- Approximately 45.9% overall MAE reduction
- 47,088 rolling forecast-slot predictions evaluated
- 96.53% global empirical uncertainty coverage
- 96.08% pooled regional uncertainty coverage

### Unseen-Location Evaluation

A Leave-One-City-Out experiment evaluates generalisation by excluding Shimla from model training and calibration.

| Metric | Held-out City Result |
|---|---:|
| MAE | 1.4920 kW |
| RMSE | 2.0342 kW |
| Empirical uncertainty coverage | 95.31% |

All reported metrics are based on synthetic electricity demand and historical weather conditions.

## Performance Visualisations

### Actual vs Predicted Demand

![Actual vs Predicted](ml/artifacts/plots/actual_vs_predicted.png)

### Random Forest vs Seasonal Naive

![Model Comparison](ml/artifacts/plots/rf_vs_seasonal_naive.png)

### Multi-Region Forecasting

![Regional Performance](ml/artifacts/plots/multiregion_city_mae.png)

### Uncertainty Calibration

![Uncertainty Coverage](ml/artifacts/plots/uncertainty_coverage.png)

### Unseen-Location Generalisation

![Unseen Location](ml/artifacts/plots/unseen_location_shimla.png)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Scientific Computing | SciPy |
| Model Serialization | Joblib |
| Input Validation | Pydantic |
| Weather Data | Open-Meteo |
| Visualisation | Matplotlib |
| Testing | Pytest |
| Code Quality | Ruff |

## Repository Structure

```text
Weather-Aware-Energy-Forecasting/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── metadata/
│   ├── download_weather.py
│   ├── prepare_data.py
│   └── locations.py
├── ml/
│   ├── artifacts/
│   ├── tests/
│   ├── baseline.py
│   ├── config.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── uncertainty.py
│   ├── predict.py
│   ├── schemas.py
│   └── demo.py
├── simulation/
│   ├── config.py
│   ├── generator.py
│   ├── hostel.py
│   ├── scenarios.py
│   └── telemetry.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.12 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

## Quick Start

Run inference using the supplied sample request and trusted local model artifacts:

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

## Reproducing the Training Pipeline

Run the following commands from the repository root. These commands may regenerate datasets and overwrite existing model artifacts.

```bash
python -m data.download_weather
python -m data.prepare_data
python -m simulation.generator
python -m simulation.scenarios
python -m ml.train
python -m ml.uncertainty
python -m ml.evaluate
```

## Testing

```bash
python -m pytest ml/tests -v
python -m ruff check ml data simulation
python -m pip check
```

The standalone Windows development environment successfully passed all 41 automated tests, dependency validation and Ruff code-quality checks.

## Limitations

- Electricity demand is synthetic rather than measured.
- Primary evaluation assumes accurate future weather information.
- Random Forest models have limited extrapolation capability during unprecedented extreme weather conditions.
- The chronological test period excludes March through June.
- Overlapping rolling forecast windows are not statistically independent.
- Empirical uncertainty coverage is not a guaranteed simultaneous 24-hour safety bound.
- Real-world deployment requires validation and recalibration using measured electricity consumption.

## Documentation

- [Machine Learning Pipeline](ml/README.md)
- [Model Card](ml/MODEL_CARD.md)
- [Inference Guide](ml/INTEGRATION.md)
- [Data Pipeline](data/README.md)
- [Simulation Methodology](simulation/README.md)

## Attribution and Provenance

Weather data provided by [Open-Meteo.com](https://open-meteo.com/).

The documented weather data license is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Preprocessing adds derived temporal, cyclical and temperature-dependent features. Dataset redistribution remains subject to applicable source terms.

This repository is a standalone presentation of my machine learning contribution to the collaborative FrostGrid energy management project, focusing on forecasting, data processing, model evaluation and local inference.

Parts of the implementation, testing and documentation were developed with AI assistance using Antigravity and ChatGPT.

## Author

**Jay Kumar**

Machine Learning | Software Engineering | Data Engineering

[GitHub](https://github.com/kumarjay-27)

