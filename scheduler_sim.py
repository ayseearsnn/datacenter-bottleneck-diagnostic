#!/usr/bin/env python3
"""Simulate constraint-aware orbital workload scheduling against the baseline.

The scheduler treats up to 20 W of each minute's offer as essential telemetry
and core work. Remaining work is deferrable and kept in a FIFO queue. Safe
windows can drain that queue within a solar/battery power budget; conservation
and critical windows run essential work only.

Battery and temperature for the scheduled case are advanced minute by minute
using the same physical parameters as ``generate_telemetry.py``. A full-load
replay is checked against the baseline log before comparing results.

Run from the ``leo_orch`` project directory:

    python src/scheduler_sim.py
"""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

if __package__:
    from .baseline_sim import (
        BATTERY_CRIT_PCT,
        BATTERY_FLOOR_PCT,
        BATTERY_WARN_PCT,
        EXPECTED_MINUTES,
        HEAVY_WORKLOAD_W,
        TEMP_MAX_C,
        contiguous_windows,
        count_events,
        load_telemetry,
    )
    from .generate_telemetry import (
        BASE_HEAT_W,
        BATTERY_CAPACITY_WH,
        BATTERY_SOC_MAX,
        BATTERY_SOC_MIN,
        CHARGE_EFFICIENCY,
        DISCHARGE_EFFICIENCY,
        HOUSEKEEPING_LOAD_W,
        INITIAL_BATTERY_SOC,
        INITIAL_TEMPERATURE_C,
        RADIATOR_CONDUCTANCE_W_PER_C,
        SOLAR_ABSORPTION_FRACTION,
        SPACE_REFERENCE_TEMPERATURE_C,
        THERMAL_CAPACITY_J_PER_C,
        WORKLOAD_HEAT_FRACTION,
    )
else:
    from baseline_sim import (
        BATTERY_CRIT_PCT,
        BATTERY_FLOOR_PCT,
        BATTERY_WARN_PCT,
        EXPECTED_MINUTES,
        HEAVY_WORKLOAD_W,
        TEMP_MAX_C,
        contiguous_windows,
        count_events,
        load_telemetry,
    )
    from generate_telemetry import (
        BASE_HEAT_W,
        BATTERY_CAPACITY_WH,
        BATTERY_SOC_MAX,
        BATTERY_SOC_MIN,
        CHARGE_EFFICIENCY,
        DISCHARGE_EFFICIENCY,
        HOUSEKEEPING_LOAD_W,
        INITIAL_BATTERY_SOC,
        INITIAL_TEMPERATURE_C,
        RADIATOR_CONDUCTANCE_W_PER_C,
        SOLAR_ABSORPTION_FRACTION,
        SPACE_REFERENCE_TEMPERATURE_C,
        THERMAL_CAPACITY_J_PER_C,
        WORKLOAD_HEAT_FRACTION,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TELEMETRY_PATH = PROJECT_ROOT / "data" / "orbital_telemetry.csv"
DEFAULT_BASELINE_LOG_PATH = PROJECT_ROOT / "outputs" / "baseline_sim_log.csv"
DEFAULT_BASELINE_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "baseline_summary.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

MINUTES_PER_HOUR = 60.0
CORE_TASK_MAX_W = 20.0
TEMP_MARGIN_C = 5.0
TEMP_RISING_NEAR_C = TEMP_MAX_C - 2.0 * TEMP_MARGIN_C
TEMP_RISING_DELTA_C = 0.0
SAFE_MAX_WORKLOAD_W = 180.0
SAFE_BATTERY_DISCHARGE_ALLOWANCE_W = 140.0
FLOAT_TOLERANCE = 1e-9

ECLIPSE_COLOR = "#8c96a0"
BASELINE_COLOR = "#4c8cbd"
SCHEDULER_COLOR = "#d95f59"

BASELINE_COLUMNS = [
    "minute",
    "timestamp_label",
    "eclipse_flag",
    "solar_power_w",
    "battery_soc",
    "temperature_c",
    "incoming_workload_w",
]


def load_baseline_log(path, telemetry):
    """Load the baseline run and ensure it represents the same telemetry day."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Baseline log not found: {path}. Run src/baseline_sim.py first."
        )
    baseline = pd.read_csv(path)
    if not set(BASELINE_COLUMNS).issubset(baseline.columns):
        raise ValueError(f"Baseline log is missing columns from {BASELINE_COLUMNS}.")
    if len(baseline) != EXPECTED_MINUTES:
        raise ValueError(
            f"Expected {EXPECTED_MINUTES} baseline rows, got {len(baseline)}."
        )
    if baseline.isna().any().any():
        raise ValueError("Baseline log contains missing values.")

    for column in BASELINE_COLUMNS:
        if column in ("minute", "timestamp_label"):
            matches = baseline[column].astype(str).to_numpy() == telemetry[
                column
            ].astype(str).to_numpy()
        else:
            matches = np.isclose(
                baseline[column].to_numpy(dtype=float),
                telemetry[column].to_numpy(dtype=float),
                rtol=0.0,
                atol=FLOAT_TOLERANCE,
            )
        if not matches.all():
            raise ValueError(
                f"Baseline log {column} does not match the telemetry CSV."
            )
    expected_workload_energy = telemetry["incoming_workload_w"] / MINUTES_PER_HOUR
    if "workload_energy_executed_wh" not in baseline:
        raise ValueError("Baseline log is missing workload_energy_executed_wh.")
    if not np.allclose(
        baseline["workload_energy_executed_wh"].to_numpy(dtype=float),
        expected_workload_energy.to_numpy(dtype=float),
        rtol=0.0,
        atol=FLOAT_TOLERANCE,
    ):
        raise ValueError("Baseline workload energy does not match telemetry.")
    return baseline


def classify_operating_mode(
    battery_soc, temperature_c, previous_temperature_c, eclipse_flag, workload_w
):
    """Select safe, conservation, or critical mode using shared limits."""
    heavy_load_during_low_battery_eclipse = (
        eclipse_flag == 1
        and workload_w >= HEAVY_WORKLOAD_W
        and battery_soc <= BATTERY_WARN_PCT
    )
    if (
        battery_soc <= BATTERY_CRIT_PCT
        or temperature_c >= TEMP_MAX_C
        or heavy_load_during_low_battery_eclipse
    ):
        return "critical"

    temperature_near_and_rising = (
        temperature_c >= TEMP_RISING_NEAR_C
        and temperature_c > previous_temperature_c + TEMP_RISING_DELTA_C
    )
    if (
        battery_soc <= BATTERY_WARN_PCT
        or temperature_c >= TEMP_MAX_C - TEMP_MARGIN_C
        or temperature_near_and_rising
    ):
        return "conservation"

    return "safe"


def update_physical_state(battery_soc, temperature_c, solar_power_w, workload_w):
    """Advance SOC and temperature one minute using generator-matched physics."""
    node_demand_w = HOUSEKEEPING_LOAD_W + workload_w
    if solar_power_w >= node_demand_w:
        battery_delta_wh = (
            (solar_power_w - node_demand_w)
            * CHARGE_EFFICIENCY
            / MINUTES_PER_HOUR
        )
    else:
        battery_delta_wh = (
            -(node_demand_w - solar_power_w)
            / DISCHARGE_EFFICIENCY
            / MINUTES_PER_HOUR
        )
    next_soc = min(
        BATTERY_SOC_MAX,
        max(
            BATTERY_SOC_MIN,
            battery_soc + battery_delta_wh / BATTERY_CAPACITY_WH * 100.0,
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
    next_temperature = temperature_c + (
        (heat_input_w - radiative_loss_w) * MINUTES_PER_HOUR
        / THERMAL_CAPACITY_J_PER_C
    )
    return next_soc, next_temperature


def replay_physical_states(telemetry, executed_workload_w):
    """Return post-minute states for a supplied sequence of executed load."""
    battery_soc = INITIAL_BATTERY_SOC
    temperature_c = INITIAL_TEMPERATURE_C
    soc_values = []
    temperature_values = []
    for row, workload_w in zip(telemetry.itertuples(index=False), executed_workload_w):
        battery_soc, temperature_c = update_physical_state(
            battery_soc,
            temperature_c,
            row.solar_power_w,
            float(workload_w),
        )
        soc_values.append(battery_soc)
        temperature_values.append(temperature_c)
    return np.asarray(soc_values), np.asarray(temperature_values)


def safe_workload_budget(solar_power_w):
    """Compute safe minute power for compute, including reserved housekeeping."""
    source_budget_w = (
        solar_power_w
        + SAFE_BATTERY_DISCHARGE_ALLOWANCE_W
        - HOUSEKEEPING_LOAD_W
    )
    return max(CORE_TASK_MAX_W, min(SAFE_MAX_WORKLOAD_W, source_budget_w))


def simulate_scheduler(telemetry):
    """Schedule each offer, drain a FIFO deferral queue, and simulate state."""
    pending = deque()
    cumulative_deferred_wh = 0.0
    cumulative_recovered_wh = 0.0
    battery_soc = INITIAL_BATTERY_SOC
    temperature_c = INITIAL_TEMPERATURE_C
    previous_temperature_c = INITIAL_TEMPERATURE_C
    records = []

    for row in telemetry.itertuples(index=False):
        incoming_w = float(row.incoming_workload_w)
        core_w = min(incoming_w, CORE_TASK_MAX_W)
        new_deferrable_wh = max(0.0, incoming_w - core_w) / MINUTES_PER_HOUR
        new_task = {
            "arrival_minute": int(row.minute),
            "remaining_wh": new_deferrable_wh,
        }
        if new_deferrable_wh > FLOAT_TOLERANCE:
            pending.append(new_task)

        mode = classify_operating_mode(
            battery_soc,
            temperature_c,
            previous_temperature_c,
            int(row.eclipse_flag),
            incoming_w,
        )
        workload_budget_w = (
            safe_workload_budget(float(row.solar_power_w))
            if mode == "safe"
            else core_w
        )
        deferrable_capacity_wh = (
            max(0.0, workload_budget_w - core_w) / MINUTES_PER_HOUR
            if mode == "safe"
            else 0.0
        )
        deferrable_executed_wh = 0.0
        recovered_this_minute_wh = 0.0

        while pending and deferrable_capacity_wh > FLOAT_TOLERANCE:
            task = pending[0]
            dispatched_wh = min(task["remaining_wh"], deferrable_capacity_wh)
            task["remaining_wh"] -= dispatched_wh
            deferrable_capacity_wh -= dispatched_wh
            deferrable_executed_wh += dispatched_wh
            if task["arrival_minute"] < int(row.minute):
                recovered_this_minute_wh += dispatched_wh
            if task["remaining_wh"] <= FLOAT_TOLERANCE:
                task["remaining_wh"] = 0.0
                pending.popleft()

        current_task_executed_wh = new_deferrable_wh - new_task["remaining_wh"]
        deferred_this_minute_wh = new_task["remaining_wh"]
        cumulative_deferred_wh += deferred_this_minute_wh
        cumulative_recovered_wh += recovered_this_minute_wh
        queued_wh = sum(task["remaining_wh"] for task in pending)
        executed_workload_w = core_w + deferrable_executed_wh * MINUTES_PER_HOUR
        battery_before = battery_soc
        temperature_before = temperature_c
        battery_soc, temperature_c = update_physical_state(
            battery_soc,
            temperature_c,
            float(row.solar_power_w),
            executed_workload_w,
        )

        records.append(
            {
                "minute": int(row.minute),
                "timestamp_label": row.timestamp_label,
                "eclipse_flag": int(row.eclipse_flag),
                "solar_power_w": float(row.solar_power_w),
                "incoming_workload_w": incoming_w,
                "baseline_battery_soc": float(row.battery_soc),
                "baseline_temperature_c": float(row.temperature_c),
                "scheduler_mode": mode,
                "battery_soc_before_execution": battery_before,
                "temperature_c_before_execution": temperature_before,
                "workload_power_budget_w": workload_budget_w,
                "critical_workload_executed_w": core_w,
                "new_deferrable_offered_wh": new_deferrable_wh,
                "new_deferrable_executed_wh": current_task_executed_wh,
                "deferrable_workload_executed_wh": deferrable_executed_wh,
                "workload_executed_w": executed_workload_w,
                "workload_energy_offered_wh": incoming_w / MINUTES_PER_HOUR,
                "workload_energy_executed_wh": (
                    executed_workload_w / MINUTES_PER_HOUR
                ),
                "new_work_deferred_wh": deferred_this_minute_wh,
                "recovered_rescheduled_wh": recovered_this_minute_wh,
                "cumulative_deferred_wh": cumulative_deferred_wh,
                "cumulative_recovered_wh": cumulative_recovered_wh,
                "queued_workload_energy_wh": queued_wh,
                "queued_task_count": len(pending),
                "battery_soc": battery_soc,
                "temperature_c": temperature_c,
            }
        )
        previous_temperature_c = temperature_before

    return pd.DataFrame.from_records(records), float(
        sum(task["remaining_wh"] for task in pending)
    )


def violation_metrics(battery_soc, temperature_c):
    """Count minutes and contiguous events at the shared battery/thermal limits."""
    battery = np.asarray(battery_soc, dtype=float)
    temperature = np.asarray(temperature_c, dtype=float)
    warn = battery <= BATTERY_WARN_PCT
    critical = battery <= BATTERY_CRIT_PCT
    floor = battery <= BATTERY_FLOOR_PCT
    thermal = temperature > TEMP_MAX_C
    return {
        "battery_warning_minutes": int(warn.sum()),
        "battery_warning_events": count_events(warn),
        "battery_critical_minutes": int(critical.sum()),
        "battery_critical_events": count_events(critical),
        "battery_floor_minutes": int(floor.sum()),
        "battery_floor_events": count_events(floor),
        "thermal_ceiling_exceedance_minutes": int(thermal.sum()),
        "thermal_ceiling_exceedance_events": count_events(thermal),
    }


def energy_metrics(offered_wh, executed_wh, deferred_wh, recovered_wh, backlog_wh):
    """Summarize offered/completed Wh and queue outcomes for one policy."""
    offered_wh = float(offered_wh)
    executed_wh = float(executed_wh)
    return {
        "offered_energy_wh": offered_wh,
        "executed_energy_wh": executed_wh,
        "completion_rate_pct": 100.0 * executed_wh / offered_wh if offered_wh else 100.0,
        "deferred_energy_wh": float(deferred_wh),
        "recovered_rescheduled_energy_wh": float(recovered_wh),
        "remaining_backlog_at_minute_1439_wh": float(backlog_wh),
    }


def build_comparison_summary(
    telemetry,
    baseline_log,
    scheduled_log,
    final_backlog_wh,
    baseline_summary,
    replay_max_errors,
):
    """Build side-by-side energy, violation, and scheduling metrics."""
    offered_wh = float(telemetry["incoming_workload_w"].sum() / MINUTES_PER_HOUR)
    baseline_executed_wh = float(
        baseline_log["workload_energy_executed_wh"].sum()
    )
    scheduler_executed_wh = float(
        scheduled_log["workload_energy_executed_wh"].sum()
    )
    baseline_violation_metrics = violation_metrics(
        baseline_log["battery_soc"], baseline_log["temperature_c"]
    )
    scheduler_violation_metrics = violation_metrics(
        scheduled_log["battery_soc"], scheduled_log["temperature_c"]
    )

    baseline = {
        "offered_energy_wh": offered_wh,
        "executed_energy_wh": baseline_executed_wh,
        "completion_rate_pct": (
            100.0 * baseline_executed_wh / offered_wh if offered_wh else 100.0
        ),
        "deferred_energy_wh": float(
            baseline_log["workload_energy_deferred_wh"].sum()
        ),
        "recovered_rescheduled_energy_wh": 0.0,
        "remaining_backlog_at_minute_1439_wh": 0.0,
        **baseline_violation_metrics,
    }
    scheduler = {
        **energy_metrics(
            offered_wh,
            scheduler_executed_wh,
            scheduled_log["new_work_deferred_wh"].sum(),
            scheduled_log["recovered_rescheduled_wh"].sum(),
            final_backlog_wh,
        ),
        **scheduler_violation_metrics,
        "minutes_in_safe_mode": int((scheduled_log["scheduler_mode"] == "safe").sum()),
        "minutes_in_conservation_mode": int(
            (scheduled_log["scheduler_mode"] == "conservation").sum()
        ),
        "minutes_in_critical_mode": int(
            (scheduled_log["scheduler_mode"] == "critical").sum()
        ),
    }
    return {
        "run": {
            "minutes_processed": int(len(telemetry)),
            "start_timestamp": telemetry["timestamp_label"].iloc[0],
            "end_timestamp": telemetry["timestamp_label"].iloc[-1],
            "baseline_summary_loaded": baseline_summary is not None,
        },
        "thresholds": {
            "battery_warn_pct_inclusive": BATTERY_WARN_PCT,
            "battery_critical_pct_inclusive": BATTERY_CRIT_PCT,
            "battery_floor_pct_inclusive": BATTERY_FLOOR_PCT,
            "thermal_ceiling_c_exclusive": TEMP_MAX_C,
            "temperature_margin_c": TEMP_MARGIN_C,
            "temperature_rising_near_threshold_c": TEMP_RISING_NEAR_C,
            "core_task_max_w": CORE_TASK_MAX_W,
            "heavy_workload_w_inclusive": HEAVY_WORKLOAD_W,
            "safe_max_workload_power_w": SAFE_MAX_WORKLOAD_W,
            "safe_battery_discharge_allowance_w": SAFE_BATTERY_DISCHARGE_ALLOWANCE_W,
        },
        "policy": {
            "critical_tasks": (
                "The first 20 W of each incoming minute is essential and never "
                "deferred; offers below 20 W are entirely essential."
            ),
            "deferrable_tasks": (
                "Incoming power above the essential-task allocation is queued "
                "FIFO in Wh."
            ),
            "safe_mode": (
                "SOC > battery warning threshold, temperature < thermal ceiling "
                "minus margin, and no rising-near-ceiling condition. Execute "
                "essential and queued work subject to solar plus safe battery "
                "allowance and the 180 W compute cap."
            ),
            "conservation_mode": (
                "SOC <= warning threshold or temperature near/rising toward the "
                "ceiling. Execute essential work only and defer compute."
            ),
            "critical_mode": (
                "SOC <= critical threshold, temperature >= ceiling, or heavy "
                "eclipse workload while SOC <= warning threshold. Execute "
                "essential work only."
            ),
            "state_model": (
                "Scheduled SOC and temperature are advanced from the same initial "
                "state and physical constants as telemetry generation. Full-load "
                "replay is checked against the baseline telemetry."
            ),
        },
        "baseline": baseline,
        "constraint_aware": scheduler,
        "baseline_full_load_replay_max_abs_error": replay_max_errors,
        "comparison": {
            "scheduled_execution_energy_difference_wh": (
                scheduler_executed_wh - baseline_executed_wh
            ),
            "battery_warning_minutes_avoided": (
                baseline_violation_metrics["battery_warning_minutes"]
                - scheduler_violation_metrics["battery_warning_minutes"]
            ),
            "battery_critical_minutes_avoided": (
                baseline_violation_metrics["battery_critical_minutes"]
                - scheduler_violation_metrics["battery_critical_minutes"]
            ),
            "thermal_exceedance_minutes_avoided": (
                baseline_violation_metrics["thermal_ceiling_exceedance_minutes"]
                - scheduler_violation_metrics["thermal_ceiling_exceedance_minutes"]
            ),
        },
    }


def shade_eclipses(ax, telemetry):
    """Add eclipse shading to a minute-indexed comparison chart."""
    eclipse = telemetry["eclipse_flag"].to_numpy(dtype=bool)
    changes = np.diff(np.r_[False, eclipse, False].astype(np.int8))
    for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1):
        ax.axvspan(
            telemetry["minute"].iloc[start] - 0.5,
            telemetry["minute"].iloc[end] + 0.5,
            color=ECLIPSE_COLOR,
            alpha=0.14,
            linewidth=0,
            zorder=0,
        )


def make_state_chart(telemetry, scheduled_log, output_path):
    """Compare baseline and scheduled battery/temperature with shared limits."""
    figure, (battery_ax, temperature_ax) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, constrained_layout=True
    )
    minutes = telemetry["minute"]
    for axis in (battery_ax, temperature_ax):
        shade_eclipses(axis, telemetry)

    battery_ax.plot(
        minutes,
        telemetry["battery_soc"],
        color=BASELINE_COLOR,
        linewidth=1.2,
        label="Baseline SOC",
    )
    battery_ax.plot(
        minutes,
        scheduled_log["battery_soc"],
        color=SCHEDULER_COLOR,
        linewidth=1.2,
        label="Scheduled SOC",
    )
    battery_ax.axhline(
        BATTERY_WARN_PCT,
        color="#e39b2f",
        linestyle="--",
        linewidth=1,
        label=f"Warning ({BATTERY_WARN_PCT:g}%)",
    )
    battery_ax.axhline(
        BATTERY_CRIT_PCT,
        color="#9b2c2c",
        linestyle=":",
        linewidth=1,
        label=f"Critical ({BATTERY_CRIT_PCT:g}%)",
    )
    battery_ax.set_ylabel("Battery SOC (%)")
    battery_ax.set_ylim(0, 105)
    battery_ax.set_title("Baseline vs. Constraint-Aware Battery and Temperature")
    battery_ax.grid(axis="y", alpha=0.25)
    battery_ax.legend(loc="upper right", ncol=2, fontsize=8)

    temperature_ax.plot(
        minutes,
        telemetry["temperature_c"],
        color=BASELINE_COLOR,
        linewidth=1.2,
        label="Baseline temperature",
    )
    temperature_ax.plot(
        minutes,
        scheduled_log["temperature_c"],
        color=SCHEDULER_COLOR,
        linewidth=1.2,
        label="Scheduled temperature",
    )
    temperature_ax.axhline(
        TEMP_MAX_C,
        color="#9b2c2c",
        linestyle="--",
        linewidth=1,
        label=f"Thermal ceiling ({TEMP_MAX_C:g} °C)",
    )
    temperature_ax.set_ylabel("Temperature (°C)")
    temperature_ax.set_xlabel("Minute of 24-hour cycle")
    temperature_ax.grid(axis="y", alpha=0.25)
    temperature_ax.legend(loc="upper right")
    temperature_ax.set_xlim(0, EXPECTED_MINUTES - 1)
    temperature_ax.xaxis.set_major_locator(MultipleLocator(120))
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def make_workload_chart(telemetry, scheduled_log, output_path):
    """Compare offered/executed power and show the scheduler's queued backlog."""
    figure, (workload_ax, queue_ax) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, constrained_layout=True
    )
    minutes = telemetry["minute"]
    for axis in (workload_ax, queue_ax):
        shade_eclipses(axis, telemetry)

    workload_ax.plot(
        minutes,
        telemetry["incoming_workload_w"],
        color=BASELINE_COLOR,
        linewidth=1.0,
        label="Baseline executed / workload offered",
    )
    workload_ax.plot(
        minutes,
        scheduled_log["workload_executed_w"],
        color=SCHEDULER_COLOR,
        linewidth=1.1,
        label="Constraint-aware executed workload",
    )
    workload_ax.plot(
        minutes,
        scheduled_log["workload_power_budget_w"],
        color="#5b7f3b",
        linewidth=0.8,
        linestyle=":",
        label="Scheduler workload budget",
    )
    workload_ax.set_ylabel("Workload power (W)")
    workload_ax.set_title("Baseline vs. Constraint-Aware Workload Execution")
    workload_ax.grid(axis="y", alpha=0.25)
    workload_ax.legend(loc="upper right", ncol=2, fontsize=8)

    queue_ax.fill_between(
        minutes,
        scheduled_log["queued_workload_energy_wh"],
        color=SCHEDULER_COLOR,
        alpha=0.28,
        label="Queued deferrable workload",
    )
    queue_ax.plot(
        minutes,
        scheduled_log["queued_workload_energy_wh"],
        color=SCHEDULER_COLOR,
        linewidth=1.0,
    )
    queue_ax.set_ylabel("Queued workload (Wh)")
    queue_ax.set_xlabel("Minute of 24-hour cycle")
    queue_ax.set_xlim(0, EXPECTED_MINUTES - 1)
    queue_ax.xaxis.set_major_locator(MultipleLocator(120))
    queue_ax.grid(axis="y", alpha=0.25)
    queue_ax.legend(loc="upper right")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def print_comparison(summary):
    """Print a concise side-by-side console table and the remaining queue."""
    baseline = summary["baseline"]
    scheduler = summary["constraint_aware"]
    rows = [
        ("Offered energy (Wh)", baseline["offered_energy_wh"], scheduler["offered_energy_wh"]),
        ("Executed energy (Wh)", baseline["executed_energy_wh"], scheduler["executed_energy_wh"]),
        ("Completion rate (%)", baseline["completion_rate_pct"], scheduler["completion_rate_pct"]),
        ("Deferred energy (Wh)", baseline["deferred_energy_wh"], scheduler["deferred_energy_wh"]),
        (
            "Recovered/rescheduled (Wh)",
            baseline["recovered_rescheduled_energy_wh"],
            scheduler["recovered_rescheduled_energy_wh"],
        ),
        (
            "Warning battery min",
            baseline["battery_warning_minutes"],
            scheduler["battery_warning_minutes"],
        ),
        (
            "Critical battery min",
            baseline["battery_critical_minutes"],
            scheduler["battery_critical_minutes"],
        ),
        (
            "Thermal exceedance min",
            baseline["thermal_ceiling_exceedance_minutes"],
            scheduler["thermal_ceiling_exceedance_minutes"],
        ),
    ]
    print("Baseline vs. constraint-aware scheduler")
    print(f"{'Metric':<32} {'Baseline':>14} {'Scheduler':>14}")
    print("-" * 62)
    for label, baseline_value, scheduler_value in rows:
        print(f"{label:<32} {baseline_value:>14.2f} {scheduler_value:>14.2f}")
    print(
        "Scheduler backlog at minute 1439: "
        f"{scheduler['remaining_backlog_at_minute_1439_wh']:.4f} Wh"
    )
    print(
        "Scheduler modes (safe/conservation/critical): "
        f"{scheduler['minutes_in_safe_mode']}/"
        f"{scheduler['minutes_in_conservation_mode']}/"
        f"{scheduler['minutes_in_critical_mode']} minutes"
    )


def run(telemetry_path, baseline_log_path, baseline_summary_path, output_dir):
    """Validate inputs, run both policies, save outputs, and check invariants."""
    telemetry = load_telemetry(telemetry_path)
    baseline_log = load_baseline_log(baseline_log_path, telemetry)
    baseline_summary = None
    if baseline_summary_path.is_file():
        with baseline_summary_path.open(encoding="utf-8") as summary_file:
            baseline_summary = json.load(summary_file)
        if baseline_summary.get("run", {}).get("minutes_processed") != EXPECTED_MINUTES:
            raise ValueError("Baseline summary does not describe a 1440-minute run.")
        summary_offered_wh = baseline_summary.get("workload_energy", {}).get(
            "offered_total_wh"
        )
        log_offered_wh = float(
            baseline_log["workload_energy_executed_wh"].sum()
        )
        if summary_offered_wh is None or not math.isclose(
            float(summary_offered_wh),
            log_offered_wh,
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            raise ValueError("Baseline summary energy does not match the baseline log.")

    # Confirm the shared energy and thermal equations reproduce the baseline.
    replay_soc, replay_temperature = replay_physical_states(
        telemetry, telemetry["incoming_workload_w"].to_numpy()
    )
    replay_max_errors = {
        "battery_soc_pct": float(
            np.max(np.abs(replay_soc - baseline_log["battery_soc"].to_numpy()))
        ),
        "temperature_c": float(
            np.max(
                np.abs(replay_temperature - baseline_log["temperature_c"].to_numpy())
            )
        ),
    }
    if max(replay_max_errors.values()) > 1e-8:
        raise AssertionError(
            "Full-load physical replay does not match baseline telemetry: "
            f"{replay_max_errors}"
        )

    scheduled_log, final_backlog_wh = simulate_scheduler(telemetry)
    summary = build_comparison_summary(
        telemetry,
        baseline_log,
        scheduled_log,
        final_backlog_wh,
        baseline_summary,
        replay_max_errors,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    schedule_path = output_dir / "scheduled_sim_log.csv"
    summary_path = output_dir / "comparison_summary.json"
    state_chart_path = output_dir / "comparison_battery_temp.png"
    workload_chart_path = output_dir / "comparison_workload.png"

    scheduled_log.to_csv(schedule_path, index=False)
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
        summary_file.write("\n")
    make_state_chart(telemetry, scheduled_log, state_chart_path)
    make_workload_chart(telemetry, scheduled_log, workload_chart_path)

    assert len(scheduled_log) == EXPECTED_MINUTES
    assert not scheduled_log.isna().any().any(), "Scheduled log contains NaNs."
    assert (
        scheduled_log["workload_energy_executed_wh"].sum()
        <= scheduled_log["workload_energy_offered_wh"].sum() + FLOAT_TOLERANCE
    ), "Scheduler cannot complete more energy than was offered."
    assert math.isclose(
        scheduled_log["queued_workload_energy_wh"].iloc[-1],
        final_backlog_wh,
        rel_tol=0.0,
        abs_tol=FLOAT_TOLERANCE,
    ), "Final queue does not match the reported backlog."
    offered_deferrable_wh = float(
        scheduled_log["new_deferrable_offered_wh"].sum()
    )
    executed_deferrable_wh = float(
        scheduled_log["deferrable_workload_executed_wh"].sum()
    )
    assert math.isclose(
        offered_deferrable_wh,
        executed_deferrable_wh + final_backlog_wh,
        rel_tol=0.0,
        abs_tol=1e-8,
    ), "Deferrable workload energy is not conserved."
    outputs = [schedule_path, summary_path, state_chart_path, workload_chart_path]
    for path in outputs:
        assert path.is_file() and path.stat().st_size > 0, (
            f"Expected output was not created: {path}"
        )

    print_comparison(summary)
    print(f"Saved scheduled log: {schedule_path}")
    print(f"Saved comparison summary: {summary_path}")
    print(f"Saved battery/temperature chart: {state_chart_path}")
    print(f"Saved workload chart: {workload_chart_path}")
    print(
        "Sanity checks passed: 1440 rows, no NaNs, workload energy conserved, "
        "baseline replay matched, outputs exist."
    )
    return summary, scheduled_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", type=Path, default=DEFAULT_TELEMETRY_PATH)
    parser.add_argument("--baseline-log", type=Path, default=DEFAULT_BASELINE_LOG_PATH)
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=DEFAULT_BASELINE_SUMMARY_PATH,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args()
    run(
        arguments.telemetry,
        arguments.baseline_log,
        arguments.baseline_summary,
        arguments.output_dir,
    )


if __name__ == "__main__":
    main()
