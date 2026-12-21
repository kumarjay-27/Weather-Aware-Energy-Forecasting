"""Configurable multi-region location and facility registry for FrostGrid."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LocationSpec:
    """Metadata and synthetic regional parameters for a supported FrostGrid city."""

    location_id: str
    display_name: str
    climate_zone: str
    latitude: float
    longitude: float
    default_facility_id: str
    seed_offset: int
    heating_scale: float = 1.0
    cooling_scale: float = 1.0
    occupancy_scale: float = 1.0
    water_heater_months: tuple[int, ...] = (11, 12, 1, 2, 3)
    default_elevation_m: float = 300.0
    raw_filename: str | None = None

    @property
    def raw_csv_name(self) -> str:
        """Return filename under ``data/raw/`` for this location's weather CSV."""
        return self.raw_filename or f"{self.location_id}_weather_2023_2025.csv"


LOCATION_REGISTRY: dict[str, LocationSpec] = {
    "jaipur": LocationSpec(
        location_id="jaipur",
        display_name="Jaipur, Rajasthan, India",
        climate_zone="semi_arid_composite",
        latitude=26.9124,
        longitude=75.7873,
        default_facility_id="hostel-01",
        seed_offset=0,
        heating_scale=1.0,
        cooling_scale=1.0,
        occupancy_scale=1.0,
        water_heater_months=(11, 12, 1, 2, 3),
        default_elevation_m=431.0,
        raw_filename="jaipur_weather_2023_2025.csv",
    ),
    "new_delhi": LocationSpec(
        location_id="new_delhi",
        display_name="New Delhi, Delhi, India",
        climate_zone="humid_subtropical",
        latitude=28.6139,
        longitude=77.2090,
        default_facility_id="hostel-delhi-01",
        seed_offset=100,
        heating_scale=1.05,
        cooling_scale=1.08,
        occupancy_scale=1.05,
        water_heater_months=(11, 12, 1, 2, 3),
        default_elevation_m=216.0,
    ),
    "shimla": LocationSpec(
        location_id="shimla",
        display_name="Shimla, Himachal Pradesh, India",
        climate_zone="himalayan_temperate",
        latitude=31.1048,
        longitude=77.1734,
        default_facility_id="hostel-shimla-01",
        seed_offset=200,
        heating_scale=1.18,
        cooling_scale=0.70,
        occupancy_scale=0.95,
        water_heater_months=(1, 2, 3, 4, 9, 10, 11, 12),
        default_elevation_m=2206.0,
    ),
    "srinagar": LocationSpec(
        location_id="srinagar",
        display_name="Srinagar, Jammu and Kashmir, India",
        climate_zone="alpine_valley",
        latitude=34.0837,
        longitude=74.7973,
        default_facility_id="hostel-srinagar-01",
        seed_offset=300,
        heating_scale=1.22,
        cooling_scale=0.75,
        occupancy_scale=0.95,
        water_heater_months=(1, 2, 3, 4, 10, 11, 12),
        default_elevation_m=1585.0,
    ),
    "mumbai": LocationSpec(
        location_id="mumbai",
        display_name="Mumbai, Maharashtra, India",
        climate_zone="tropical_coastal",
        latitude=19.0760,
        longitude=72.8777,
        default_facility_id="hostel-mumbai-01",
        seed_offset=400,
        heating_scale=0.80,
        cooling_scale=1.12,
        occupancy_scale=1.05,
        water_heater_months=(12, 1),
        default_elevation_m=14.0,
    ),
    "bengaluru": LocationSpec(
        location_id="bengaluru",
        display_name="Bengaluru, Karnataka, India",
        climate_zone="moderate_plateau",
        latitude=12.9716,
        longitude=77.5946,
        default_facility_id="hostel-bengaluru-01",
        seed_offset=500,
        heating_scale=0.85,
        cooling_scale=0.85,
        occupancy_scale=1.02,
        water_heater_months=(11, 12, 1, 2),
        default_elevation_m=920.0,
    ),
}

# Maps facility_id -> location_id
FACILITY_TO_LOCATION: dict[str, str] = {
    spec.default_facility_id: spec.location_id
    for spec in LOCATION_REGISTRY.values()
}


def get_location(location_id: str) -> LocationSpec:
    """Return ``LocationSpec`` for a known location_id or raise KeyError."""
    if location_id not in LOCATION_REGISTRY:
        raise KeyError(
            f"Unknown location_id '{location_id}'. "
            f"Available: {list(LOCATION_REGISTRY.keys())}"
        )
    return LOCATION_REGISTRY[location_id]


def resolve_facility_location(facility_id: str) -> LocationSpec | None:
    """Resolve a known facility_id to its ``LocationSpec``, or None if unseen."""
    loc_id = FACILITY_TO_LOCATION.get(facility_id)
    if loc_id is None:
        return None
    return LOCATION_REGISTRY[loc_id]
