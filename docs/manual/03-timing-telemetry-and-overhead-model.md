# 3. Timing, Telemetry, and Overhead Model

## 3.1. Occupancy Preservation and Perturbation Control

A profiler changes what it measures unless its resource footprint and instruction scheduling impact are controlled explicitly. In AIKET, the primary hardware red line is **Occupancy preservation**: avoiding any drop in resident CTAs per SM and avoiding compiler-induced Register Spill.

Several mechanisms work together to keep perturbation low:

- **Register reuse before allocation**: The splicer first searches for dead uniform registers (UR), uniform predicates (UP), and per-role unused GPRs already inside the kernel's allocation.
- **Occupancy-neutral register headroom**: When static allocation must grow on a non-`USETMAXREG` kernel, `--extra-registers auto` calculates the hardware register-file granularity plateau so additional GPRs are drawn only when theoretical resident CTAs per SM remain unchanged.
- **Fixed compact slab sizing**: Omitted `--capacity` auto-fits 1019 records (8,192 B per warp) or 123 records (1,024 B per warp) to avoid crossing power-of-2 allocation boundaries unnecessarily.
- **Store Sinking and In-Register Aggregation**: Optional `--probe-schedule sink` separates timestamp sampling from global memory store placement within the same basic block, and `--record-mode reg-sum` eliminates in-loop global stores entirely for narrowed hotspots.
- **Warmup launch skipping**: `--skip-launches N` allows one-time CUPTI setup, module loading, and runtime splicing to complete on uncaptured warmup launches so multi-GPU arrival skew is avoided.

## 3.2. Clock Domains and Calibration

AIKET records three distinct clock domains and converts between them explicitly without assuming a constant frequency across SMs or ranks:

1. **SM clock (`CS2R SR_CLOCKLO`)**: Fast per-SM cycle counter sampled directly inside instrumented probes. Intervals within a single CTA and SM use unwrapped SM cycle differences.
2. **GPU global timer (`globaltimer`)**: Cross-SM nanosecond timer recorded in each warp header at entry and exit. AIKET fits a per-SM linear mapping between SM cycles and global timer nanoseconds to place intervals from different SMs onto a common launch timeline.
3. **Host monotonic and realtime clocks**: Recorded around kernel launch and synchronization to compute host bracket slack and multi-rank alignment in `aiket merge` and multi-GPU `show`.

Each capture reports clock coverage in `clock_summary`: how many SMs were fitted, how many fell back to a default frequency, the observed SM MHz min/max range, any short-span SMs excluded from fitting, and median early-to-late frequency drift percentage.

## 3.3. Hardware Telemetry Co-Observation

AIKET pairs warp-level timelines with two optional hardware telemetry collectors:

- **Periodic PM Sampling (`--pm`)**: Uses CUPTI periodic sampling in a single pass with `TriageCompute` presets (`default`, `minimal`, `full`) at a configurable interval (default 1,000 ns = 1 MHz). Metrics are aligned to the warp timeline using bracketed `(globaltimer_ns, cupti_before_ns, cupti_after_ns)` anchors, reporting explicit `alignment` (`anchored` or `unanchored`) and `anchor_uncertainty_ns`.
  - Default preset packs up to 20–25 curves in one pass: SM Active, Tensor Active, Inst Exec, FMA/ALU/SFU/Uniform pipes, L1TEX throughput, SMEM wavefronts, L1-to-XBAR/TMA requests, L2 throughput and hit rate, DRAM total/read/write, active warps, allocated registers/SMEM, NVLink TX/RX (auto-skipped when absent), and CUDA 13.3+ bonus metrics (L1 hit rate, active CTAs, DSMEM, long/short scoreboard stalls).
  - Full preset rotates up to 3 single-pass configs across consecutive synchronized launches without kernel replay.
- **PC Sampling (`--pcsamp`)**: Runs a single uninstrumented CUPTI PC Sampling pre-pass (`pcsamp.json`) before splicing. Sampling period is `2^LOG2` cycles (default 7 = 128 cycles). Supports both `kernel_serialized` (default) and `continuous` modes (`--pcsamp-continuous`) for concurrent multi-stream or multi-GPU launches. Note that PC Sampling flattens time across the launch; AIKET uses it to weight automatic site placement and report stall reasons, not to replace timeline intervals.

## 3.4. Fidelity Status and Uninstrumented Verification

Every summary emits a structured `fidelity` block declaring whether observations are trustworthy enough to act on:

- `status`: `ok`, `caution`, or `incomplete`.
- `backend`: `standalone_sm_clock` (post-compile binary patching) or `source_sm_clock` (recompiled CUDA C++ backend).
- `register_delta`: Static GPR change relative to the original binary.
- `window_shifted_sites`: Number of probe sites whose sample PC moved away from `requested_pc` due to safety or resource constraints.
- `issues`: Actionable strings flagging overflowed warps, wrapped Ring Buffers, truncated histories, fallback SM clocks, deferred CTA barriers (`probe_barriers` v1), mixed-SM CTAs, or unknown backends.

When paired timings from uninstrumented and instrumented executions are available (CSV with `uninstrumented_us` and `instrumented_us` columns), pass them to `aiket report --timings pairs.csv` to embed measured perturbation directly in the HTML report. Without paired measurements, perturbation stays explicitly marked as unknown. Final speedup claims always require uninstrumented, warmed, order-swapped measurements.
