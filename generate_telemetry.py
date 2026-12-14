#!/usr/bin/env python3
"""Generate a deterministic, one-day LEO compute-node telemetry dataset.

Run with ``python src/generate_telemetry.py`` from this directory, or invoke
the script by absolute path. The CSV is always written to ``data/`` beside
the project root.
"""

import csv
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path


MINUTES_PER_DAY = 1_440
ORBIT_PERIOD_MINUTES = 92
ECLIPSE_MINUTES = 32
DAYLIGHT_MINUTES = ORBIT_PERIOD_MINUTES - ECLIPSE_MINUTES
START_TIME = datetime(2025, 1, 1, tzinfo=timezone.utc)
RANDOM_SEED = 42

BATTERY_CAPACITY_WH = 2_400.0
CHARGE_EFFICIENCY = 0.94
DISCHARGE_EFFICIENCY = 0.92
HOUSEKEEPING_LOAD_W = 18.0
BATTERY_SOC_MIN = 5.0
BATTERY_SOC_MAX = 100.0
INITIAL_BATTERY_SOC = 80.0
INITIAL_TEMPERATURE_C = 35.0

THERMAL_CAPACITY_J_PER_C = 24_000.0
RADIATOR_CONDUCTANCE_W_PER_C = 1.3
SPACE_REFERENCE_TEMPERATURE_C = 3.0
WORKLOAD_HEAT_FRACTION = 0.90
SOLAR_ABSORPTION_FRACTION = 0.10
BASE_HEAT_W = 10.0

CSV_COLUMNS = [
    "minute",
    "timestamp_label",
    "eclipse_flag",
    "solar_power_w",
    "battery_soc",
    "temperature_c",
    "incoming_workload_w",
]


def simulate_workloads(rng):
    """Return minute-by-minute background load with periodic compute bursts."""
    workloads = []
    burst_minutes_remaining = 0
    burst_load = 0.0

    for minute in range(MINUTES_PER_DAY):
        # A burst starts near the sunlight-to-eclipse boundary every two orbits.
        if (
            burst_minutes_remaining == 0
            and minute % (2 * ORBIT_PERIOD_MINUTES) == 52
        ):
            burst_minutes_remaining = rng.randint(26, 35)
            burst_load = rng.uniform(100.0, 160.0)

        if burst_minutes_remaining > 0:
            workload = burst_load + rng.uniform(-5.0, 5.0)
            burst_minutes_remaining -= 1
        else:
            workload = rng.uniform(15.0, 35.0)
        workloads.append(min(160.0, max(15.0, workload)))

    return workloads


def simulate_telemetry():
    """Simulate orbital conditions and the node's battery and temperature."""
    rng = random.Random(RANDOM_SEED)
    workloads = simulate_workloads(rng)
    battery_soc = INITIAL_BATTERY_SOC
    temperature_c = INITIAL_TEMPERATURE_C
    rows = []

    for minute, workload_w in enumerate(workloads):
        orbit_phase = minute % ORBIT_PERIOD_MINUTES
        eclipse_flag = int(orbit_phase >= DAYLIGHT_MINUTES)

        if eclipse_flag:
            solar_power_w = 0.0
        else:
            # Smooth daylight arc with zero generation at either terminator.
            daylight_position = orbit_phase / DAYLIGHT_MINUTES
            solar_power_w = 200.0 * math.sin(math.pi * daylight_position)

        node_demand_w = HOUSEKEEPING_LOAD_W + workload_w
        if solar_power_w >= node_demand_w:
            battery_energy_change_wh = (
                (solar_power_w - node_demand_w) * CHARGE_EFFICIENCY / 60.0
            )
        else:
            battery_energy_change_wh = (
                -(node_demand_w - solar_power_w) / DISCHARGE_EFFICIENCY / 60.0
            )
        battery_soc = min(
            BATTERY_SOC_MAX,
            max(
                BATTERY_SOC_MIN,
                battery_soc + battery_energy_change_wh / BATTERY_CAPACITY_WH * 100.0,
            ),
        )

        heat_input_w = (
            BASE_HEAT_W
            + WORKLOAD_HEAT_FRACTION * workload_w
            + SOLAR_ABSORPTION_FRACTION * solar_power_w
        )
        radiative_loss_w = RADIATOR_CONDUCTANCE_W_PER_C * (
            temperature_c - SPACE_REFERENCE_TEMPERATURE_C
        )
        temperature_c += (
            (heat_input_w - radiative_loss_w) * 60.0 / THERMAL_CAPACITY_J_PER_C
        )

        timestamp = START_TIME + timedelta(minutes=minute)
        rows.append(
            {
                "minute": minute,
                "timestamp_label": timestamp.isoformat().replace("+00:00", "Z"),
                "eclipse_flag": eclipse_flag,
                "solar_power_w": solar_power_w,
                "battery_soc": battery_soc,
                "temperature_c": temperature_c,
                "incoming_workload_w": workload_w,
            }
        )

    return rows


def verify_dataset(rows):
    """Fail loudly if the generated data violates its schema or ranges."""
    assert len(rows) == MINUTES_PER_DAY, f"Expected 1440 rows, got {len(rows)}"
    assert all(list(row) == CSV_COLUMNS for row in rows), "Unexpected CSV schema"
    assert all(row["timestamp_label"] for row in rows), "Empty timestamp label"
    assert all(
        math.isfinite(row[column])
        for row in rows
        for column in CSV_COLUMNS
        if column != "timestamp_label"
    ), "Telemetry contains a NaN or infinite value"
    assert all(
        row["solar_power_w"] == 0.0
        for row in rows
        if row["eclipse_flag"] == 1
    ), "Solar generation must be zero during eclipse"

    ranges = {
        "minute": (0, MINUTES_PER_DAY - 1),
        "eclipse_flag": (0, 1),
        "solar_power_w": (0.0, 220.0),
        "battery_soc": (BATTERY_SOC_MIN, BATTERY_SOC_MAX),
        "temperature_c": (0.0, 90.0),
        "incoming_workload_w": (15.0, 160.0),
    }
    for column, (minimum, maximum) in ranges.items():
        values = [row[column] for row in rows]
        assert min(values) >= minimum, f"{column} is below its reasonable range"
        assert max(values) <= maximum, f"{column} is above its reasonable range"


def write_csv(rows, output_path):
    """Write all telemetry rows using the required column order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows):
    """Print simple min, max, and mean summaries for the numeric columns."""
    print(f"Generated {len(rows)} telemetry rows.")
    for column in CSV_COLUMNS:
        if column == "timestamp_label":
            continue
        values = [row[column] for row in rows]
        print(
            f"{column}: min={min(values):.2f}, "
            f"max={max(values):.2f}, mean={sum(values) / len(values):.2f}"
        )


def main():
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "data" / "orbital_telemetry.csv"
    rows = simulate_telemetry()
    verify_dataset(rows)
    write_csv(rows, output_path)
    print_summary(rows)
    print(f"Saved dataset to {output_path}")


if __name__ == "__main__":
    main()
