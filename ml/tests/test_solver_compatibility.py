"""Solver-independent forecasting & SciPy MILP (HiGHS) compatibility tests."""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from ml.config import HORIZON_HOURS, SCHEMA_VERSION
from ml.predict import generate_forecast
from ml.schemas import ForecastSource
from ml.uncertainty import compute_available_capacity, compute_safe_baseline
from simulation.scenarios import generate_scenario


def test_scipy_milp_deterministic_binary_smoke() -> None:
    """Verify SciPy HiGHS MILP solves a known binary scheduling problem exactly."""
    # 2 appliances (8 kW, 6 kW), 3 slots, capacity=10 kW/slot -> cannot overlap
    # Variables: [A0, A1, A2, B0, B1, B2] in {0, 1}
    c = np.array([1.0, 5.0, 3.0, 4.0, 1.0, 2.0], dtype=float)
    integrality = np.ones(6, dtype=int)
    bounds = Bounds(lb=0.0, ub=1.0)

    # Constraints:
    #   A0 + A1 + A2 == 1
    #   B0 + B1 + B2 == 1
    #   8*At + 6*Bt <= 10  for t=0,1,2
    a_mat = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1],
            [8, 0, 0, 6, 0, 0],
            [0, 8, 0, 0, 6, 0],
            [0, 0, 8, 0, 0, 6],
        ],
        dtype=float,
    )
    lb = np.array([1.0, 1.0, -np.inf, -np.inf, -np.inf])
    ub = np.array([1.0, 1.0, 10.0, 10.0, 10.0])

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(a_mat, lb, ub),
    )

    assert res.success is True
    assert res.status == 0
    assert np.allclose(res.x, np.round(res.x))
    assert np.isclose(res.fun, 2.0)
    # Optimal choice: A at t=0 (cost 1), B at t=1 (cost 1)
    assert np.allclose(np.round(res.x), [1, 0, 0, 0, 1, 0])


def test_forecast_api_integrates_with_scipy_milp_and_preserves_overload() -> None:
    """Verify real 24h forecast outputs drive SciPy MILP scheduling and overload detection."""
    sc = generate_scenario("normal_winter_day")
    req = {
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
    resp = generate_forecast(req)
    assert resp.forecast_source == ForecastSource.ML
    assert len(resp.forecast) == HORIZON_HOURS

    # Essential baseline loads must never appear as flexible appliance requests
    essential_ids = {"essential", "lighting", "networking", "refrigeration"}
    flex_ids = {app["appliance_id"] for app in sc.flexible_requests}
    assert essential_ids.isdisjoint(flex_ids)
    for app in sc.flexible_requests:
        assert {
            "appliance_id",
            "power_kw",
            "duration_slots",
            "earliest_start_slot",
            "latest_permissible_slot",
            "latest_end_slot",
            "priority",
            "interruptible",
        }.issubset(app.keys())

    safe_baseline = np.array(
        [compute_safe_baseline(s.baseline_kw, s.uncertainty_kw) for s in resp.forecast],
        dtype=float,
    )
    avail_capacity = np.array(
        [compute_available_capacity(s.capacity_kw, sb) for s, sb in zip(resp.forecast, safe_baseline)],
        dtype=float,
    )

    # Schedule contiguous start slots for each flexible appliance using SciPy MILP
    # Decision variable x[i, t] = 1 iff appliance i starts at slot t
    n_apps = len(sc.flexible_requests)
    n_vars = n_apps * HORIZON_HOURS
    costs = np.zeros(n_vars, dtype=float)
    rows = []
    lbs = []
    ubs = []

    for i, app in enumerate(sc.flexible_requests):
        dur = int(app["duration_slots"])
        e_start = int(app["earliest_start_slot"])
        l_start = int(app["latest_permissible_slot"])
        prio = float(app["priority"])

        # Each appliance starts exactly once inside [e_start, l_start]
        row_start = np.zeros(n_vars, dtype=float)
        row_outside = np.zeros(n_vars, dtype=float)
        for t in range(HORIZON_HOURS):
            idx = i * HORIZON_HOURS + t
            # Prefer higher-capacity slots to break ties cleanly
            costs[idx] = prio * (safe_baseline[t] + 0.01 * t)
            if e_start <= t <= l_start:
                row_start[idx] = 1.0
            else:
                row_outside[idx] = 1.0
        rows.extend([row_start, row_outside])
        lbs.extend([1.0, 0.0])
        ubs.extend([1.0, 0.0])

    # Slot capacity constraints: sum_{i, s in [t-dur+1..t]} P_i * x[i, s] <= avail_capacity[t]
    for t in range(HORIZON_HOURS):
        row_cap = np.zeros(n_vars, dtype=float)
        for i, app in enumerate(sc.flexible_requests):
            dur = int(app["duration_slots"])
            pwr = float(app["power_kw"])
            for s in range(max(0, t - dur + 1), t + 1):
                row_cap[i * HORIZON_HOURS + s] = pwr
        rows.append(row_cap)
        lbs.append(-np.inf)
        ubs.append(float(avail_capacity[t]))

    res = milp(
        c=costs,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(np.vstack(rows), np.array(lbs), np.array(ubs)),
    )
    assert res.success is True
    assert np.allclose(res.x, np.round(res.x))

    # Verify physical capacity safety on every slot
    x_mat = np.round(res.x).reshape(n_apps, HORIZON_HOURS)
    for t in range(HORIZON_HOURS):
        flex_kw_t = sum(
            float(app["power_kw"])
            * sum(
                x_mat[i, s]
                for s in range(max(0, t - int(app["duration_slots"]) + 1), t + 1)
            )
            for i, app in enumerate(sc.flexible_requests)
        )
        assert safe_baseline[t] + flex_kw_t <= resp.forecast[t].capacity_kw + 1e-6


def test_representative_scenarios_and_negative_capacity_overload() -> None:
    """Verify all 8 operational scenarios and negative available_capacity_kw preservation."""
    scenario_names = (
        "normal_winter_day",
        "cold_wave",
        "near_capacity_demand",
        "baseline_overload",
        "unexpected_demand_spike",
        "summer_peak_demand",
        "missing_weather_forecast",
        "insufficient_historical_observations",
    )
    for name in scenario_names:
        sc = generate_scenario(name)
        resp = generate_forecast(
            {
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
        )
        assert len(resp.forecast) == HORIZON_HOURS
        expected_src = (
            ForecastSource.SEASONAL_NAIVE
            if name in ("missing_weather_forecast", "insufficient_historical_observations")
            else ForecastSource.ML
        )
        assert resp.forecast_source == expected_src

    # Verify negative available capacity is preserved unclipped on overloaded capacity
    sc_over = generate_scenario("baseline_overload")
    resp_over = generate_forecast(
        {
            "schema_version": SCHEMA_VERSION,
            "facility_id": "hostel-01",
            "forecast_start": sc_over.forecast_start,
            "timezone": "Asia/Kolkata",
            "slot_minutes": 60,
            "horizon_hours": HORIZON_HOURS,
            "capacity_kw": 40.0,
            "recent_observations": sc_over.recent_observations,
            "future_weather": sc_over.future_weather,
        }
    )
    avails = [
        compute_available_capacity(
            s.capacity_kw,
            compute_safe_baseline(s.baseline_kw, s.uncertainty_kw),
        )
        for s in resp_over.forecast
    ]
    assert min(avails) < 0.0
