"""Shared feature construction for one-minute orbital telemetry forecasts."""

import numpy as np


ORBIT_PERIOD_MINUTES = 92
ECLIPSE_MINUTES = 32
DAYLIGHT_MINUTES = ORBIT_PERIOD_MINUTES - ECLIPSE_MINUTES
BURST_CADENCE_MINUTES = 2 * ORBIT_PERIOD_MINUTES
BURST_START_PHASE_MINUTE = 52

FEATURE_COLUMNS = [
    "eclipse_flag",
    "solar_power_w",
    "battery_soc",
    "temperature_c",
    "incoming_workload_w",
    "next_solar_power_w",
    "expected_next_workload_w",
    "orbit_phase_sin",
    "orbit_phase_cos",
]
TARGET_COLUMNS = ["battery_soc", "temperature_c"]


def build_next_step_features(current_rows):
    """Build model features from observed rows without using future telemetry."""
    features = current_rows[
        [
            "minute",
            "eclipse_flag",
            "solar_power_w",
            "battery_soc",
            "temperature_c",
            "incoming_workload_w",
        ]
    ].copy()
    next_minutes = features["minute"].to_numpy() + 1
    next_orbit_phase = next_minutes % ORBIT_PERIOD_MINUTES
    next_eclipse = next_orbit_phase >= DAYLIGHT_MINUTES
    daylight_position = next_orbit_phase / DAYLIGHT_MINUTES

    features["next_solar_power_w"] = np.where(
        next_eclipse, 0.0, 200.0 * np.sin(np.pi * daylight_position)
    )
    current_workload = features["incoming_workload_w"].to_numpy()
    burst_starts_next_minute = (
        next_minutes % BURST_CADENCE_MINUTES == BURST_START_PHASE_MINUTE
    )
    features["expected_next_workload_w"] = np.where(
        burst_starts_next_minute,
        130.0,
        np.where(current_workload >= 80.0, current_workload, 25.0),
    )

    orbit_phase = 2.0 * np.pi * next_orbit_phase / ORBIT_PERIOD_MINUTES
    features["orbit_phase_sin"] = np.sin(orbit_phase)
    features["orbit_phase_cos"] = np.cos(orbit_phase)
    return features[FEATURE_COLUMNS].reset_index(drop=True)
