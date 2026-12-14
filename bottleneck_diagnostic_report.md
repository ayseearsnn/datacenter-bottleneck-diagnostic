# Data Center Energy & Bottleneck Diagnostic

**Run date:** 2026-12-14T19:29:21.970380+00:00  
**Data source:** data/raw/mit-supercloud/datacenter-challenge/202201/gpu/0000/10047800340911-r4858666-n830961.csv  
**Aligned windows:** 4 at 5 minutes  
**Nodes observed:** 1  
**Power scope:** Per-GPU device telemetry

## Executive readout

- **Detected bottleneck events:** 0
- **Total event duration:** 0 minutes
- **Estimated Loss Bill:** $0.00
- **Scenario savings estimate:** $0.00
- **Peak load:** 0.124 kW baseline → 0.122 kW simulated

Estimates are directional operational diagnostics, not utility invoices or guaranteed savings. See assumptions below.

## Observed telemetry

- **Peak observed window power:** 0.124 kW
- **Mean GPU utilization:** 73.6 %
- **Maximum observed temperature:** 43.0 °C
- **Power cap used:** 0.123 kW (95th percentile)
- **PUE readings:** 0; **queue-wait readings:** 0

## Loss Bill

| Impact | Estimated amount |
|---|---:|
| Energy cost | $0.00 |
| Peak demand cost | $0.00 |
| Capacity opportunity cost | $0.00 |
| Constrained capacity | 0.00 kWh |
| Queue delay | 0.00 hours |

## Bottleneck events

No sustained events met the configured thresholds in the observed data.

## Intervention scenario

- Apply dynamic power guardrails during windows above the configured power cap.
- Prioritize queue handling during high-utilization windows.
- Baseline: 0 events / 0 event-minutes.
- Simulated: 0 events / 0 event-minutes.

## Assumptions and next steps

- Telemetry is aggregated into fixed windows; missing node windows are marked as sensor gaps, not idle.
- A percentile-based power cap is calculated from this input interval; it is not a facility limit. Short traces should be treated as exploratory.
- Cost estimates apply configured energy, demand, and capacity rates. Peak demand charge is applied once to the highest sustained power event in the analyzed interval; capacity opportunity cost is charged for thermal/queue event duration and constrained thermal capacity uses the configured fraction.
- The what-if scenario is a simplified envelope (power reduction in above-cap windows and queue-wait reduction at high utilization), not a control action or production scheduling recommendation.
- Validate mapped columns, site tariffs, sensor sampling cadence, workload flexibility, and facility-level PUE attribution with operators before financial or operational decisions.
