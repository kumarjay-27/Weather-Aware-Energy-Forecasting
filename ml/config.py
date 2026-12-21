"""Central configuration for FrostGrid forecasting."""

import os
from pathlib import Path
from zoneinfo import ZoneInfo

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

ARTIFACT_DIR = Path(
    os.environ.get("ENERGYFORECAST_ARTIFACT_DIR") or (PROJECT_ROOT / "ml" / "artifacts")
)

MODEL_ARTIFACT_NAME = "baseline_rf_model.joblib"
MODEL_METADATA_NAME = "model_metadata.json"
CALIBRATION_ARTIFACT_NAME = "uncertainty_calibration.json"

MULTIREGION_MODEL_ARTIFACT_NAME = "multiregion_rf_model.joblib"
MULTIREGION_MODEL_METADATA_NAME = "multiregion_model_metadata.json"
MULTIREGION_CALIBRATION_ARTIFACT_NAME = "multiregion_uncertainty_calibration.json"


# Facility configuration
FACILITY_ID = "hostel-01"
FACILITY_CAPACITY_KW = 60.0
HOSTEL_OCCUPANCY = 200


# Forecast configuration
SCHEMA_VERSION = "1.0"
TIMEZONE = "Asia/Kolkata"
LOCAL_TIMEZONE = ZoneInfo(TIMEZONE)

SLOT_MINUTES = 60
HORIZON_HOURS = 24
HISTORY_HOURS = 168
SEASONAL_PERIOD_HOURS = 24


# Model configuration
RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

UNCERTAINTY_QUANTILE = 0.95

MODEL_VERSION = "1.0.0"


# Weather configuration
HEATING_BALANCE_TEMP_C = 18.0
COOLING_BALANCE_TEMP_C = 24.0

# Forecast features
LAG_HOURS = (1, 24, 48, 168)
ROLLING_WINDOWS = (3, 6, 24)
