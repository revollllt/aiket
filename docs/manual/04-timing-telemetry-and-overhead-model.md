# 4. Timing, Telemetry and Overhead

A probe records a cycle count. A PM sample covers a time window. A benchmark measures a complete execution. These observations use different clocks and answer different questions. Preserve the original units when following a finding back to the trace.

## 4.1. Three clocks

| Clock | Observation | Valid use |
| --- | --- | --- |
| SM-local `SR_CLOCKLO` | The binary recorder reads a 32-bit cycle counter. An ordinary event retains its low 26 bits. | Subtract unwrapped values on the same SM to measure an interval in cycles. |
| Device `SR_GLOBALTIMER` | A 64-bit nanosecond reading paired with an SM clock at entry, exit and explicit sync sites | Calibrate SM clocks onto one GPU timeline. |
| CUPTI and host clocks | CUPTI PM timestamps and brackets around device timer reads, plus host launch and synchronization brackets | Align device samples to the trace or estimate cross-rank offsets with stated uncertainty. |

![Two clock anchors map a probe at cycle 2000 to 1152 ns. A separate CUPTI bracket has a midpoint of 8020 ns and half-width of 20 ns.](figures/fig4-clock-domains-and-telemetry.svg)

*Figure 4. Two independent arithmetic examples. The left panel interpolates within one SM. The right panel locates a timer read between two CUPTI timestamps.*

### Unwrap before converting

[The scanner](../../aiket/timeline/scan.py) recovers ordinary event times from ordered modular deltas. A 26-bit clock repeats every 67,108,864 cycles. An adjacent pair alone cannot say how many full wraps occurred. Entry, exit and mid-kernel anchors constrain the reconstruction. If the available records admit ambiguous clocks, inspect `ambiguous_clock_warps` and add a `--sync` inside the long region. A sync takes two slots.

[The calibrator](../../aiket/timeline/calibration.py) fits a separate piecewise-linear map for each SM. For adjacent unwrapped anchors `(c0, t0)` and `(c1, t1)`, a probe at cycle `c` maps to

```text
rate = (t1 - t0) / (c1 - c0)
t    = t0 + round((c - c0) × rate)
```

In Figure 4 the rate is 1,024 / 2,000 = 0.512 ns/cycle. The midpoint lies 512 ns after the first anchor, at 1,152 ns. A change in boost frequency between those observations remains unresolved. For a short interval on one SM, retain its cycle count even when displaying calibrated nanoseconds.

The calibration code models 32 ns timer ticks, corrects eligible runs of quantized segments, and accepts rates in the range 0.1–5.0 ns/cycle. Invalid segments can use a fallback rate, normally derived from 1,800 MHz. Inspect `clock_summary` and `fidelity` for fitted SMs, fallback SMs, fallback segments and quantization. A fallback is an estimate. It cannot recover the actual frequency during the missing interval.

## 4.2. Align periodic samples

With `--pm` the runtime collects device metrics during the traced workload. The default request is 1,000 ns per sample. Verify the delivered sample intervals, gaps, metric list and dropped data in `pm.json`. A requested interval alone does not establish coverage.

For each valid anchor, [`fit_pm_clock`](../../aiket/analysis/pm.py) pairs the GPU timer with the integer midpoint of the surrounding CUPTI timestamps. `anchor_uncertainty_ns` is the largest rounded-up half-width of those brackets. If the anchors span at least 100 µs and the endpoint slope is within 0.001 of one, AIKET fits that slope. Otherwise it uses a unit slope and the middle sorted offset. With no usable anchors, the PM timeline is unanchored. Avoid assigning a short device dip to one warp when alignment or sampling granularity is too coarse.

| `--pm-preset` | Requested budget | Interpretation |
| --- | --- | --- |
| `minimal` | One configuration | SM activity, tensor activity, L2 and DRAM throughput |
| `default` | One configuration | Adds compatible compute, scheduler, memory and interconnect metrics as available |
| `full` | Up to three configurations | May rotate across target launches. Check provenance before comparing a secondary metric with an individual warp visit. |

`--pm-metrics` replaces the preset with a custom single-pass list. Supported groups depend on the chip and toolkit. A device sample can include other active work. Even with clock anchors, verify the origin of [PM window queries](11-cli-examples-and-transcripts.md) when `hardware_utilization.window_ns` is absent. [Chapter 5](05-bottleneck-analysis-and-diagnostics.md) describes how AIKET accounts for utilization windows.

### PC Sampling has a separate time scope

`--auto pcsamp` runs the uninstrumented workload first. The runtime asks CUPTI for samples with period `2^LOG2` cycles, normally `2^7 = 128`. The default mode is serialized. `--pcsamp-continuous` requests continuous collection. The prepass aggregates reasons by PC, writes `pcsamp.json` and can influence site selection. The resulting histogram does not locate a stall at a particular timestamp in the later instrumented launch.

### Multiple devices

Two devices have independent global clocks. A merge can use host brackets for alignment. Check the selected method and `host_bracket_slack_ns` for each rank. If the putative lead between two ranks is smaller than the alignment uncertainty, timing alone cannot establish their order. Within a rank, its own recorded durations remain useful.

## 4.3. Separate completeness, attribution and perturbation

1. **Did the recorder retain the data?** Read `fidelity.status` and `issues`. Structural loss takes precedence over warnings. [Figure 12](12-environment-and-troubleshooting.md) shows the decision order.
2. **What did the interval measure?** Compare requested and effective sites. A moved boundary, a possible barrier wait in a probe or uncertain control flow can weaken attribution even if both endpoints exist. Inspect the original instructions and the interval's attribution grade.
3. **How much did instrumentation cost?** Loading an extra image, executing probes, writing records and changing scheduling can affect the measurement. Register reuse, bounded buffers and delayed stores limit particular costs. The trace alone cannot measure their combined effect.

For matched, warmed whole-kernel device timings, pass `aiket report OUT -o report.html --timings pairs.csv`. Each row needs positive finite values in µs. The following numbers illustrate the calculation.

```csv
uninstrumented_us,instrumented_us,candidate_uninstrumented_us,candidate_instrumented_us
100,104,99,106
102,105,101,107
101,106,100,108
```

The original's paired costs are 4, 3 and 5 µs. The median is 4 µs and the median absolute deviation is 1 µs. `delta_pct` is the median of the individual percentage changes. The two candidate columns are optional as a pair. Here the candidate is 1 µs faster without probes and 2 µs slower with probes, so `ranking_reversed` is true. This is why the [timing reader](../../aiket/analysis/fidelity.py) keeps both comparisons. Evaluate the final edit with probes disabled.

---

[Manual](index.md)  ·  [Previous](03-profiling-and-optimization-workflow.md)  ·  [Next](05-bottleneck-analysis-and-diagnostics.md)
