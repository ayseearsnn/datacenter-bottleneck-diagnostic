#!/usr/bin/env python3
"""Measure a blind, no-deferral execution baseline over one LEO telemetry day.

Every minute's offered workload is counted as executed in full, regardless of
eclipse, battery state, or temperature. Battery and thermal readings are the
provided telemetry measurements; this script flags their stress thresholds
but does not alter the workload or recalculate those readings.

Run from the project directory:

    python src/baseline_sim.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "orbital_telemetry.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

EXPECTED_MINUTES = 1_440
MINUTES_PER_HOUR = 60.0

# These are explicit Week 3 comparison thresholds, not execution gates:
# the blind baseline still executes all offered work when any threshold trips.
BATTERY_WARN_PCT = 50.0
BATTERY_CRIT_PCT = 25.0
BATTERY_FLOOR_PCT = 5.0
TEMP_MAX_C = 50.0
HEAVY_WORKLOAD_W = 100.0

REQUIRED_COLUMNS = [
    "minute",
    "timestamp_label",
    "eclipse_flag",
    "solar_power_w",
    "battery_soc",
    "temperature_c",
    "incoming_workload_w",
]
NUMERIC_COLUMNS = [
    "minute",
    "eclipse_flag",
    "solar_power_w",
    "battery_soc",
    "temperature_c",
    "incoming_workload_w",
]
BATTERY_BANDS = ["nominal", "conservation", "critical", "floor"]
ECLIPSE_COLOR = "#8c96a0"
STRESS_COLOR = "#d95f59"


def load_telemetry(input_path):
    """Load and validate the expected one-minute, 24-hour telemetry series."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Telemetry CSV not found: {input_path}")

    frame = pd.read_csv(input_path)
    if list(frame.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            "Telemetry CSV columns do not match the required schema: "
            f"{list(frame.columns)}"
        )
    if len(frame) != EXPECTED_MINUTES:
        raise ValueError(
            f"Expected exactly {EXPECTED_MINUTES} rows, got {len(frame)}."
        )
    if frame.isna().any().any():
        raise ValueError("Telemetry CSV contains missing values.")
    if not np.isfinite(frame[NUMERIC_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Telemetry CSV contains non-finite numeric values.")
    if not np.array_equal(frame["minute"].to_numpy(), np.arange(EXPECTED_MINUTES)):
        raise ValueError("Minute values must be sequential from 0 through 1439.")
    if not frame["eclipse_flag"].isin([0, 1]).all():
        raise ValueError("eclipse_flag must contain only 0 or 1.")
    if (frame["solar_power_w"] < 0).any():
        raise ValueError("solar_power_w cannot be negative.")
    if (frame["incoming_workload_w"] < 0).any():
        raise ValueError("incoming_workload_w cannot be negative.")
    if not frame.loc[frame["eclipse_flag"] == 1, "solar_power_w"].eq(0.0).all():
        raise ValueError("solar_power_w must be zero during eclipse.")

    frame["timestamp"] = pd.to_datetime(
        frame["timestamp_label"], utc=True, errors="raise"
    )
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError("timestamp_label values must be chronological.")
    if not frame["timestamp"].diff().dropna().eq(pd.Timedelta(minutes=1)).all():
        raise ValueError("timestamp_label values must be one minute apart.")
    return frame


def contiguous_windows(frame, flag_column):
    """Return inclusive row-index ranges for each contiguous true interval."""
    active = frame[flag_column].to_numpy(dtype=bool)
    changes = np.diff(np.r_[False, active, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts, ends))


def build_baseline_log(frame):
    """Record full execution and per-minute battery, thermal, and stress flags."""
    log = frame[REQUIRED_COLUMNS].copy()
    log["workload_energy_offered_wh"] = log["incoming_workload_w"] / MINUTES_PER_HOUR
    # Blind baseline has no scheduler gate: all offered workload is executed.
    log["workload_energy_executed_wh"] = log["workload_energy_offered_wh"]
    log["workload_energy_deferred_wh"] = 0.0

    log["battery_conservation_flag"] = log["battery_soc"] <= BATTERY_WARN_PCT
    log["battery_critical_flag"] = log["battery_soc"] <= BATTERY_CRIT_PCT
    log["battery_floor_flag"] = log["battery_soc"] <= BATTERY_FLOOR_PCT
    log["thermal_violation_flag"] = log["temperature_c"] > TEMP_MAX_C
    log["eclipse_workload_flag"] = log["eclipse_flag"].eq(1)
    log["heavy_workload_flag"] = log["incoming_workload_w"] >= HEAVY_WORKLOAD_W

    log["battery_band"] = np.select(
        [
            log["battery_soc"] <= BATTERY_FLOOR_PCT,
            log["battery_soc"] <= BATTERY_CRIT_PCT,
            log["battery_soc"] <= BATTERY_WARN_PCT,
        ],
        ["floor", "critical", "conservation"],
        default="nominal",
    )
    log["high_stress_flag"] = (
        log["eclipse_workload_flag"]
        | log["battery_conservation_flag"]
        | log["thermal_violation_flag"]
    )
    log["heavy_workload_stress_flag"] = (
        log["heavy_workload_flag"] & log["high_stress_flag"]
    )

    stress_reasons = []
    for row in log.itertuples(index=False):
        reasons = []
        if row.eclipse_flag == 1:
            reasons.append("eclipse")
        if row.battery_soc <= BATTERY_WARN_PCT:
            reasons.append("battery_conservation")
        if row.temperature_c > TEMP_MAX_C:
            reasons.append("thermal_violation")
        stress_reasons.append("|".join(reasons) if reasons else "none")
    log["stress_reasons"] = stress_reasons
    return log


def count_events(flags):
    """Count contiguous true runs, distinct from the number of flagged minutes."""
    values = np.asarray(flags, dtype=bool)
    return int(np.count_nonzero(np.diff(np.r_[False, values, False].astype(np.int8)) == 1))


def get_stress_windows(log):
    """Summarize and rank contiguous windows with eclipse or limit stress."""
    windows = []
    for start, end in contiguous_windows(log, "high_stress_flag"):
        window = log.iloc[start : end + 1]
        windows.append(
            {
                "start_minute": int(window["minute"].iloc[0]),
                "end_minute": int(window["minute"].iloc[-1]),
                "start_timestamp": window["timestamp_label"].iloc[0],
                "end_timestamp": window["timestamp_label"].iloc[-1],
                "duration_minutes": int(len(window)),
                "workload_energy_wh": float(
                    window["workload_energy_executed_wh"].sum()
                ),
                "heavy_workload_minutes": int(window["heavy_workload_flag"].sum()),
                "eclipse_minutes": int(window["eclipse_workload_flag"].sum()),
                "battery_conservation_minutes": int(
                    window["battery_conservation_flag"].sum()
                ),
                "thermal_violation_minutes": int(
                    window["thermal_violation_flag"].sum()
                ),
                "peak_workload_w": float(window["incoming_workload_w"].max()),
            }
        )
    return sorted(
        windows,
        key=lambda item: (
            item["workload_energy_wh"],
            item["heavy_workload_minutes"],
            item["duration_minutes"],
        ),
        reverse=True,
    )


def build_summary(log, stress_windows):
    """Compute full-day offered/executed energy, battery, thermal, and stress metrics."""
    offered_energy_wh = float(log["workload_energy_offered_wh"].sum())
    executed_energy_wh = float(log["workload_energy_executed_wh"].sum())
    stress_mask = log["high_stress_flag"]
    eclipse_mask = log["eclipse_workload_flag"]

    return {
        "baseline": (
            "Blind static execution: all incoming workload runs immediately; "
            "no eclipse-, battery-, or temperature-based deferral/throttling."
        ),
        "telemetry_state_source": (
            "battery_soc and temperature_c are read from the input telemetry; "
            "the baseline flags thresholds but does not recalculate those states."
        ),
        "thresholds": {
            "battery_warn_pct_inclusive": BATTERY_WARN_PCT,
            "battery_critical_pct_inclusive": BATTERY_CRIT_PCT,
            "battery_floor_pct_inclusive": BATTERY_FLOOR_PCT,
            "thermal_ceiling_c_exclusive": TEMP_MAX_C,
            "heavy_workload_w_inclusive": HEAVY_WORKLOAD_W,
            "high_stress_definition": (
                "eclipse_flag == 1 OR battery_soc <= battery warn threshold "
                "OR temperature_c > thermal ceiling"
            ),
        },
        "run": {
            "minutes_processed": int(len(log)),
            "start_timestamp": log["timestamp_label"].iloc[0],
            "end_timestamp": log["timestamp_label"].iloc[-1],
            "eclipse_minutes": int(eclipse_mask.sum()),
            "heavy_workload_minutes": int(log["heavy_workload_flag"].sum()),
            "heavy_workload_stress_minutes": int(
                log["heavy_workload_stress_flag"].sum()
            ),
        },
        "workload_energy": {
            "unit": "Wh",
            "offered_total_wh": offered_energy_wh,
            "executed_total_wh": executed_energy_wh,
            "deferred_total_wh": float(log["workload_energy_deferred_wh"].sum()),
            "eclipse_executed_wh": float(
                log.loc[eclipse_mask, "workload_energy_executed_wh"].sum()
            ),
            "high_stress_executed_wh": float(
                log.loc[stress_mask, "workload_energy_executed_wh"].sum()
            ),
            "heavy_workload_during_stress_wh": float(
                log.loc[
                    log["heavy_workload_stress_flag"],
                    "workload_energy_executed_wh",
                ].sum()
            ),
            "execution_fraction_pct": (
                100.0 * executed_energy_wh / offered_energy_wh
                if offered_energy_wh
                else 100.0
            ),
        },
        "battery": {
            "minimum_soc_pct": float(log["battery_soc"].min()),
            "maximum_soc_pct": float(log["battery_soc"].max()),
            "minutes_at_or_below_warn": int(log["battery_conservation_flag"].sum()),
            "minutes_at_or_below_critical": int(log["battery_critical_flag"].sum()),
            "minutes_at_floor": int(log["battery_floor_flag"].sum()),
            "threshold_event_counts": {
                "at_or_below_warn": count_events(log["battery_conservation_flag"]),
                "at_or_below_critical": count_events(log["battery_critical_flag"]),
                "at_floor": count_events(log["battery_floor_flag"]),
            },
            "minutes_by_band": {
                band: int((log["battery_band"] == band).sum())
                for band in BATTERY_BANDS
            },
        },
        "temperature": {
            "unit": "degrees_C",
            "minimum_c": float(log["temperature_c"].min()),
            "maximum_c": float(log["temperature_c"].max()),
            "mean_c": float(log["temperature_c"].mean()),
            "ceiling_exceeded_minutes": int(log["thermal_violation_flag"].sum()),
            "ceiling_violation_events": count_events(log["thermal_violation_flag"]),
        },
        "stress": {
            "high_stress_minutes": int(stress_mask.sum()),
            "high_stress_events": count_events(stress_mask),
            "heavy_workload_stress_events": count_events(
                log["heavy_workload_stress_flag"]
            ),
            "top_windows": stress_windows[:10],
        },
    }


def shade_intervals(ax, log, flag_column, color, alpha, label):
    """Shade contiguous active intervals on a minute-indexed chart."""
    first_label = label
    for start, end in contiguous_windows(log, flag_column):
        ax.axvspan(
            log["minute"].iloc[start] - 0.5,
            log["minute"].iloc[end] + 0.5,
            color=color,
            alpha=alpha,
            linewidth=0,
            label=first_label,
            zorder=0,
        )
        first_label = None


def make_battery_temperature_chart(log, output_path):
    """Plot battery and temperature against limits with eclipse shading."""
    figure, (battery_ax, temperature_ax) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, constrained_layout=True
    )
    minutes = log["minute"]
    shade_intervals(
        battery_ax, log, "eclipse_workload_flag", ECLIPSE_COLOR, 0.16, "Eclipse"
    )
    battery_ax.plot(
        minutes, log["battery_soc"], color="#1769aa", linewidth=1.35, label="Battery SOC"
    )
    battery_ax.axhline(
        BATTERY_WARN_PCT,
        color="#e39b2f",
        linestyle="--",
        linewidth=1,
        label=f"Conservation threshold ({BATTERY_WARN_PCT:g}%)",
    )
    battery_ax.axhline(
        BATTERY_CRIT_PCT,
        color=STRESS_COLOR,
        linestyle="--",
        linewidth=1,
        label=f"Critical threshold ({BATTERY_CRIT_PCT:g}%)",
    )
    battery_ax.axhline(
        BATTERY_FLOOR_PCT,
        color="#7b1fa2",
        linestyle=":",
        linewidth=1,
        label=f"Battery floor ({BATTERY_FLOOR_PCT:g}%)",
    )
    battery_ax.set_ylabel("Battery SOC (%)")
    battery_ax.set_ylim(0, 105)
    battery_ax.set_title("Blind Baseline: Battery and Thermal State")
    battery_ax.grid(axis="y", alpha=0.25)
    battery_ax.legend(loc="upper right", ncol=2, fontsize=8)

    shade_intervals(
        temperature_ax, log, "eclipse_workload_flag", ECLIPSE_COLOR, 0.16, "Eclipse"
    )
    temperature_ax.plot(
        minutes,
        log["temperature_c"],
        color="#c05621",
        linewidth=1.35,
        label="Temperature",
    )
    temperature_ax.axhline(
        TEMP_MAX_C,
        color=STRESS_COLOR,
        linestyle="--",
        linewidth=1,
        label=f"Thermal ceiling ({TEMP_MAX_C:g} °C)",
    )
    temperature_ax.set_ylabel("Temperature (°C)")
    temperature_ax.set_xlabel("Minute of 24-hour cycle")
    temperature_ax.grid(axis="y", alpha=0.25)
    temperature_ax.legend(loc="upper right")
    temperature_ax.set_xlim(0, EXPECTED_MINUTES - 1)
    temperature_ax.xaxis.set_major_locator(plt.MultipleLocator(120))

    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def make_workload_chart(log, output_path):
    """Plot all executed load and highlight heavy load during stress windows."""
    figure, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    shade_intervals(
        ax, log, "high_stress_flag", STRESS_COLOR, 0.10, "High-stress interval"
    )
    colors = np.where(log["heavy_workload_stress_flag"], STRESS_COLOR, "#4c8cbd")
    ax.bar(
        log["minute"],
        log["incoming_workload_w"],
        width=1.0,
        color=colors,
        linewidth=0,
        label="Executed workload",
        zorder=2,
    )
    ax.axhline(
        HEAVY_WORKLOAD_W,
        color="#333333",
        linestyle="--",
        linewidth=1,
        label=f"Heavy workload ({HEAVY_WORKLOAD_W:g} W)",
    )
    ax.set_title("Blind Baseline: Full Workload Execution and Stress Windows")
    ax.set_xlabel("Minute of 24-hour cycle")
    ax.set_ylabel("Incoming workload (W)")
    ax.set_xlim(0, EXPECTED_MINUTES - 1)
    ax.xaxis.set_major_locator(plt.MultipleLocator(120))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        handles=[
            Patch(facecolor="#4c8cbd", label="Executed workload"),
            Patch(facecolor=STRESS_COLOR, label="Heavy workload during stress"),
            Patch(facecolor=STRESS_COLOR, alpha=0.10, label="High-stress interval"),
            plt.Line2D(
                [0], [0], color="#333333", linestyle="--",
                label=f"Heavy workload threshold ({HEAVY_WORKLOAD_W:g} W)"
            ),
        ],
        loc="upper right",
        ncol=2,
        fontsize=8,
    )
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def print_summary(summary):
    """Print concise daily metrics and the highest-load stress windows."""
    battery = summary["battery"]
    temperature = summary["temperature"]
    energy = summary["workload_energy"]
    print("Blind static execution baseline: all offered workload executed.")
    print(f"Minutes processed: {summary['run']['minutes_processed']}")
    print(
        f"Workload energy: offered={energy['offered_total_wh']:.2f} Wh, "
        f"executed={energy['executed_total_wh']:.2f} Wh, "
        f"deferred={energy['deferred_total_wh']:.2f} Wh"
    )
    print(
        f"Executed during eclipse: {energy['eclipse_executed_wh']:.2f} Wh; "
        f"during high stress: {energy['high_stress_executed_wh']:.2f} Wh"
    )
    print(
        "Battery minutes by band: "
        + ", ".join(
            f"{name}={minutes}"
            for name, minutes in battery["minutes_by_band"].items()
        )
    )
    print(
        f"Battery threshold minutes: <= {BATTERY_WARN_PCT:g}%="
        f"{battery['minutes_at_or_below_warn']}, <= {BATTERY_CRIT_PCT:g}%="
        f"{battery['minutes_at_or_below_critical']}, at floor="
        f"{battery['minutes_at_floor']}"
    )
    print(
        f"Temperature: min={temperature['minimum_c']:.2f} °C, "
        f"mean={temperature['mean_c']:.2f} °C, max={temperature['maximum_c']:.2f} °C; "
        f"above {TEMP_MAX_C:g} °C={temperature['ceiling_exceeded_minutes']} min"
    )
    print(
        f"Stress events: {summary['stress']['high_stress_events']} total; "
        f"{summary['stress']['heavy_workload_stress_events']} heavy-load stress events"
    )
    print("Top stress windows by executed workload energy:")
    if not summary["stress"]["top_windows"]:
        print("  None.")
    for window in summary["stress"]["top_windows"][:5]:
        print(
            f"  min {window['start_minute']}-{window['end_minute']} "
            f"({window['duration_minutes']} min): "
            f"{window['workload_energy_wh']:.2f} Wh workload, "
            f"{window['heavy_workload_minutes']} heavy-load min, "
            f"{window['eclipse_minutes']} eclipse min"
        )


def run(input_path, output_dir):
    """Run the baseline, write all requested artifacts, and verify them."""
    telemetry = load_telemetry(input_path)
    baseline_log = build_baseline_log(telemetry)
    stress_windows = get_stress_windows(baseline_log)
    summary = build_summary(baseline_log, stress_windows)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "baseline_sim_log.csv"
    summary_path = output_dir / "baseline_summary.json"
    battery_chart_path = output_dir / "baseline_battery_temp.png"
    workload_chart_path = output_dir / "baseline_workload.png"

    baseline_log.to_csv(log_path, index=False)
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
        summary_file.write("\n")
    make_battery_temperature_chart(baseline_log, battery_chart_path)
    make_workload_chart(baseline_log, workload_chart_path)

    assert len(baseline_log) == EXPECTED_MINUTES
    assert not baseline_log.isna().any().any(), "Baseline log contains NaNs."
    assert np.allclose(
        baseline_log["workload_energy_offered_wh"],
        baseline_log["workload_energy_executed_wh"],
    ), "Static baseline must execute all offered workload."
    assert baseline_log["workload_energy_deferred_wh"].eq(0.0).all()
    output_paths = [
        log_path,
        summary_path,
        battery_chart_path,
        workload_chart_path,
    ]
    for path in output_paths:
        assert path.is_file() and path.stat().st_size > 0, (
            f"Expected output was not created: {path}"
        )

    print_summary(summary)
    print(f"Saved baseline log: {log_path}")
    print(f"Saved baseline summary: {summary_path}")
    print(f"Saved battery/temperature chart: {battery_chart_path}")
    print(f"Saved workload chart: {workload_chart_path}")
    print("Sanity checks passed: 1440 rows, no NaNs, full execution, outputs exist.")
    return summary, baseline_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args()
    run(arguments.input_csv, arguments.output_dir)


if __name__ == "__main__":
    main()
