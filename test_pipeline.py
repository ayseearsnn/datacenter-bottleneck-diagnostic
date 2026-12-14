from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bottleneck_detector import POWER, detect_bottlenecks
from src.cost_ledger import build_loss_bill
from src.ingest_align import align_telemetry
from src.scenario_simulator import simulate_interventions
from src.schema_mapper import canonicalize_frame


def _config() -> dict:
    return {
        "window_minutes": 5,
        "power_cap_percentile": 95,
        "power_cap_kw": 100,
        "min_sustained_minutes": 10,
        "temp_warn_c": 30,
        "pue_warn_threshold": 1.6,
        "queue_wait_multiplier": 2,
        "unit_power_cost_usd_per_kwh": 0.12,
        "peak_demand_charge_usd_per_kw": 18,
        "hourly_capacity_opportunity_cost_usd_per_hour": 250,
        "high_load_util_pct": 70,
        "thermal_headroom_loss_fraction": 0.05,
        "simulation_power_reduction_fraction": 0.12,
        "simulation_queue_wait_reduction_fraction": 0.2,
    }


def _telemetry(powers: list[float]) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=len(powers), freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "node_id": "node-a",
            "gpu_id": "gpu0",
            "job_id": "batch-job",
            "power_w": powers,
            "gpu_util_pct": [90.0] * len(powers),
            "mem_util_pct": [80.0] * len(powers),
            "temp_c": [32.0] * len(powers),
            "pue": [1.7] * len(powers),
            "queue_wait_sec": [100.0] * len(powers),
        }
    )


def test_schema_mapping_normalizes_vendor_column_names() -> None:
    raw = pd.DataFrame(
        {
            "Date Time": ["2026-01-01T00:00:00Z"],
            "Hostname": ["gpu-01"],
            "GPU Power (W)": [500.0],
            "GPU Utilization": [75],
        }
    )
    canonical = canonicalize_frame(raw)
    assert canonical.loc[0, "node_id"] == "gpu-01"
    assert canonical.loc[0, "power_w"] == 500
    assert canonical.loc[0, "gpu_util_pct"] == 75


def test_mit_supercloud_schema_maps_epoch_seconds_and_preserves_extra_metrics() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": [1632719875.772],
            "gpu_index": [0],
            "utilization_gpu_pct": [76],
            "utilization_memory_pct": [45],
            "temperature_gpu": [41],
            "power_draw_W": [117.5],
            "power_limit_W": [250.0],
        }
    )
    canonical = canonicalize_frame(
        raw, "10047800340911-r4858666-n830961.csv"
    )
    assert canonical.loc[0, "timestamp"] == pd.Timestamp("2021-09-27T05:17:55.772Z")
    assert canonical.loc[0, "job_id"] == "10047800340911"
    assert canonical.loc[0, "node_id"] == "830961"
    assert canonical.loc[0, "gpu_id"] == "0"
    assert canonical.loc[0, "power_w"] == 117.5
    assert canonical.loc[0, "power_limit_W"] == 250


def test_alignment_distinguishes_sensor_gap_from_true_idle() -> None:
    frame = _telemetry([0.0, 0.0])
    frame.loc[0, "gpu_util_pct"] = 0
    frame.loc[1, "timestamp"] = pd.Timestamp("2026-01-01T00:10:00Z")
    frame.loc[1, "gpu_util_pct"] = 0
    aligned = align_telemetry(frame, 5)
    assert aligned["is_idle"].tolist() == [True, False, True]
    assert aligned["is_sensor_gap"].tolist() == [False, True, False]


def test_alignment_averages_per_gpu_power_over_high_frequency_samples() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:00:00.1Z",
                    "2026-01-01T00:00:00.1Z",
                ],
                format="mixed",
                utc=True,
            ),
            "node_id": ["node-a"] * 4,
            "gpu_id": ["0", "1", "0", "1"],
            "job_id": ["job-a"] * 4,
            "power_w": [100.0, 200.0, 300.0, 400.0],
            "gpu_util_pct": [10.0, 30.0, 30.0, 50.0],
            "mem_util_pct": [20.0, 40.0, 40.0, 60.0],
            "temp_c": [30.0, 32.0, 31.0, 33.0],
            "pue": [pd.NA] * 4,
            "queue_wait_sec": [pd.NA] * 4,
            "power_limit_W": [250.0] * 4,
        }
    )
    aligned = align_telemetry(raw, 5)
    assert aligned.loc[0, "power_w"] == 500
    assert aligned.loc[0, "gpu_util_pct"] == 30
    assert aligned.loc[0, "sample_count"] == 4
    assert aligned.loc[0, "power_limit_W"] == 250


def test_detector_requires_sustained_power_and_thermal_events() -> None:
    aligned = align_telemetry(_telemetry([120_000, 125_000, 130_000]), 5)
    events, thresholds = detect_bottlenecks(aligned, _config())
    assert thresholds["power_cap_kw"] == 100
    assert POWER in set(events["bottleneck_type"])
    assert events["duration_minutes"].min() == 15
    assert events["severity_score"].between(0, 100).all()


def test_cost_ledger_and_simulation_report_positive_delta() -> None:
    aligned = align_telemetry(_telemetry([120_000] * 6), 5)
    config = _config()
    events, thresholds = detect_bottlenecks(aligned, config)
    bill = build_loss_bill(events, aligned, config, thresholds["power_cap_kw"])
    scenario = simulate_interventions(aligned, config, thresholds["power_cap_kw"])
    assert bill["estimated_total_cost_usd"] > 0
    assert bill["line_items"]
    assert all(
        item["energy_cost_usd"] == 0
        for item in bill["line_items"]
        if item["bottleneck_type"] != POWER
    )
    assert scenario["post_intervention"]["peak_load_kw"] < scenario["baseline"]["peak_load_kw"]
    assert scenario["estimated_savings_usd"] > 0


def test_peak_demand_charge_is_not_multiplied_across_events() -> None:
    aligned = align_telemetry(_telemetry([120_000] * 3 + [80_000] * 3 + [130_000] * 3), 5)
    config = _config()
    events, thresholds = detect_bottlenecks(aligned, config)
    bill = build_loss_bill(events, aligned, config, thresholds["power_cap_kw"])
    power_items = [
        item for item in bill["line_items"] if item["bottleneck_type"] == POWER
    ]
    assert len(power_items) == 2
    assert bill["demand_cost_usd"] == 540
