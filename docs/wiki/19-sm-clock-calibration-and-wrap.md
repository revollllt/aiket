# 19 Multi-SM Clock Calibration & 26-bit / 32-bit Counter Wrap Recovery: The Mathematics of `AnchorCalibrator`

> Compatibility examples in this chapter refer to `archive/official-iket-compat`. See [Getting Started](../../GETTING_STARTED.md) for current commands.

> Language: **English** | [中文](19-sm-clock-calibration-and-wrap.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand why the hot path samples the 32-bit per-SM local clock `SR_CLOCKLO` rather than the 64-bit `SR_GLOBALTIMER`, master `u32_delta` / `s32_delta` and 26-bit incremental unwrap arithmetic, walk through `AnchorCalibrator`'s piecewise-linear calibration model (which tracks DVFS drift and interpolates cleanly across wrap boundaries), and examine the four-tier multi-GPU / cross-node timeline alignment strategy in `align_trace_clocks()`.
>
> **Source**: [aiket/timeline/calibration.py](../../aiket/timeline/calibration.py), [aiket/analysis/decode.py](../../aiket/analysis/decode.py)

---

## 19.1 Why Sample `%clock` (`SR_CLOCKLO`) on the Hot Path and `%globaltimer` Only at Anchors?

NVIDIA GPUs expose two commonly used hardware timers:
- **`SR_CLOCKLO` (32-bit, independent per SM)**: Very low read overhead—requires only **1 32-bit GPR**—with single-cycle resolution (~0.5–0.7 ns). However, each SM's counter starts at an arbitrary offset, its frequency drifts dynamically under power/thermal management (Boost / DVFS), and a 32-bit counter wraps roughly every 2.86 seconds at 1.5 GHz (or every **~44.7 ms** once packed into the low 26 bits in Standalone mode).
- **`SR_GLOBALTIMER` (64-bit, GPU-wide nanoseconds)**: Naturally synchronized across all SMs and never wraps in practice. However, reading it occupies an **even-aligned 64-bit GPR pair** (hard to carve out in kernels running at 240/255 registers), Standalone probes encode a more conservative `Control(stall=13, yield_flag=True)` around it, and its hardware tick step depends on the target architecture (for example, on Hopper it is typically coarser than single-cycle `SR_CLOCKLO`).

AIKET combines the strengths of both: **the hot path reads only the low-overhead `SR_CLOCKLO` (1 GPR)**, while **`INIT` (entry), `EXIT` (exit), and optional inline `SYNC` sites** collect back-to-back `(SR_CLOCKLO, SR_GLOBALTIMER)` anchor pairs. During offline CPU decoding, piecewise-linear calibration projects every per-SM local cycle count cleanly onto the GPU-wide nanosecond timeline.

---

## 19.2 Two Forms of 32-bit Wrap Arithmetic and 26-bit Monotonic Unwrapping

In [aiket/timeline/calibration.py](../../aiket/timeline/calibration.py#L47-L53), two one-line bitwise operations form the foundation of all wrap-safe arithmetic:

```python
MASK32 = 0xFFFFFFFF
HALF32 = 1 << 31

def u32_delta(start: int, end: int) -> int:
    """Unsigned forward modular difference: suited to monotonically advancing adjacent anchors or [start, end] spans."""
    return (end - start) & MASK32

def s32_delta(reference: int, sample: int) -> int:
    """Signed nearest modular difference (range [-2^31, 2^31 - 1]): finds the shortest offset from a reference anchor."""
    return ((sample - reference + HALF32) & MASK32) - HALF32
```

In Standalone mode ([aiket/timeline/scan.py](../../aiket/timeline/scan.py#L209)), each event slot's `tag` shifts `SR_CLOCKLO` left by 6 bits, retaining the low **26 bits** (`MASK26 = (1 << 26) - 1`). Because events within a single warp are written monotonically in time, the decoder maintains a 64-bit monotonic absolute cycle cursor `previous`:
1. Upon entering a warp, initialize `previous = cal.unwrap_sample(entry_sm_clock)` from the full 32-bit `entry_sm_clock` in the warp header.
2. For each ordinary event `word`, advance via **26-bit unsigned forward modular difference**:
   ```python
   previous += ((word >> SITE_ID_BITS) - previous) & MASK26
   ```
   **Exact precondition**: The 26-bit modular difference is uniquely unambiguous only when both the gap from `entry_sm_clock` to the first surviving record and the gap between any two consecutive surviving records are strictly less than one full revolution (**`< 2^26` cycles**, ~44.7 ms at 1.5 GHz). Note that in `ring` overflow mode, if the overwritten prefix itself spanned more than `2^26` cycles, the first jump from `entry_sm_clock` to the oldest surviving record will undercount by one or more full revolutions (`67,108,864` cycles each).
3. If an inline **`SYNC` anchor** is encountered (carrying a full 32-bit `sync_clock`), the decoder advances via 32-bit modular difference `previous += (sync_clock - previous) & 0xFFFFFFFF` (this updates the baseline for subsequent events only—it does not retroactively adjust already-emitted records—and consecutive `SYNC` anchors must likewise stay `< 2^32` cycles apart).

---

## 19.3 `AnchorCalibrator`: Piecewise-Linear Calibration and Three-Tier Slope Fallback

Dozens of warps can execute on the same SM, and each warp contributes `(sm_clock, global_ns)` anchors at `INIT`, `SYNC`, and `EXIT`—together forming a dense trajectory spanning the kernel's lifetime.

In [aiket/timeline/calibration.py](../../aiket/timeline/calibration.py#L59-L232), `AnchorCalibrator` builds the calibration model in four steps.

### Step 1: Sort, Guard Inter-Warp Skew, and Unwrap 32-bit Anchors (`L133-L152`)
Sort all anchors for the SM by `(global_ns, sm_clock)`, discarding duplicates where `delta_gt <= 0` as well as skewed inter-warp anchors where `delta_gt < HALF32 * MIN_NS_PER_CYCLE` and `s32_delta(prev_sm, anchor.sm_clock) <= 0` (preventing tiny cross-warp clock skew from triggering a false `2^32` wraparound). Accumulate surviving consecutive anchors using `u32_delta(prev_sm, anchor.sm_clock)` into a strictly increasing absolute cycle axis `unwrapped = [(sm_abs, gt_ns), ...]` (consecutive anchors must remain `< 2^32` cycles apart). In parallel, use `setdefault` to record each raw 32-bit value's **first-seen** unwrapped cycle in `first_clock` and sort `raw_clocks` for binary search.

### Step 2: Construct Piecewise Slopes, Coalesce Spans, and Cap Single-Tick Slopes (`L154-L193`)
Each adjacent pair of unwrapped anchors `(sm0, gt0)` and `(sm1, gt1)` forms a `CalibratedSegment`:

$$\text{rate} = \frac{\text{gt}_1 - \text{gt}_0}{\text{sm}_1 - \text{sm}_0} \quad (\text{ns / cycle})$$

AIKET accepts rates from 0.1 to 5.0 ns/cycle. It measures gaps of at least 1000 ns directly and combines shorter gaps until they span `min(1000, total_gt_span)` ns. The cycle-weighted median of valid spans gives the SM's body rate, `measured_ns_per_cycle`. Gaps large enough to hide a full `CLOCKLO` wrap are excluded and use a fallback rate.

Adjacent warp headers can straddle a 32 ns `GLOBALTIMER` tick only a few cycles apart. [`clamp_quantized_runs`](../../aiket/timeline/calibration.py#L80-L114) groups consecutive one-tick segments with positive cycle counts and raw rates of at least 0.1 ns/cycle, including segments at the body rate.

Every contiguous subwindow must satisfy `(ticks - 1) × 32 ≤ total_cycles × min(5, 1.5 × body_rate)`. A running prefix minimum checks all subwindows in linear time using exact fractions. If all pass, only slopes above the body rate are lowered to it. A single violation preserves the entire block's original slopes and fallback flags.

For example, at 0.5 ns/cycle, two ticks over 62 cycles qualify. Two ticks over four cycles require at least 8 ns/cycle, so two invalid two-cycle gaps retain their fallback flags. `clock_summary.quantized_calibration_segments` counts clamped segments for information only. Actual fallback segments contribute to `fidelity.fallback_calibration_segments` and trigger `caution` on an otherwise complete trace.

`StandaloneScan.__init__()` ([scan.py:154](../../aiket/timeline/scan.py#L154)) implements a **three-tier slope fallback**:
1. Prefer each SM's own measured `measured_ns_per_cycle` and piecewise segment slopes.
2. Compute the launch-wide `fallback` as the median across SMs with a valid `measured_ns_per_cycle`. When it differs from the nominal rate, update `cal.fallback_rate` in place for SMs with no remaining fallback segments and rebuild only those still using fallback slopes.
3. Only if the entire launch has no valid measured segment does it fall back to the caller-supplied `sm_clock_mhz` (defaulting to `DEFAULT_SM_CLOCK_MHZ = 1800.0`).

> Note: [aiket/clock_sync.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/clock_sync.py) (which calls `calibration.py:calibrate_decoded_results()`) is a separate entry point for offline calibration of decoded official IKET JSON traces: it prefers building a per-warp (`locIdx`) `AnchorCalibrator` and falls back to the same-SM calibrator when per-warp anchors are unavailable.

### Step 3: Unwrap an Arbitrary 32-bit Sample (`unwrap_sample`, `L206-L216`)
- If the caller supplies `hint_unwrapped_sm`, return `hint + s32_delta(hint & MASK32, raw)` directly.
- Otherwise, run `bisect_left` over the sorted circular `raw_clocks`, inspect only the two circularly adjacent anchor values, and choose the anchor minimizing **`abs(s32_delta(c, raw))`** (breaking ties toward the earlier `c`). Note that if the total capture spans more than one full 32-bit revolution and no `hint_unwrapped_sm` is passed, `first_clock` retains only the first occurrence, so a repeated raw clock maps to the earlier revolution.

### Step 4: Piecewise-Linear Interpolation, Monotonic Clamping, and Extrapolation (`unwrapped_to_ns`, `L218-L232`)
- If `unwrapped_sm` lies inside `[first.sm_start, last.sm_end)`, locate its enclosing `segment` in $O(\log M)$ via `bisect_right(self.segment_ends, unwrapped_sm)` and clamp the linear interpolation at `segment.gt_end` (preventing a fallback slope on an invalid anchor pair from overshooting `gt_end` and breaking monotonicity):
  $$\text{ns} = \min\!\Bigl(\text{gt}_{\text{end}},\; \text{gt}_{\text{start}} + \operatorname{round}\!\bigl((\text{sm} - \text{sm}_{\text{start}}) \cdot \text{rate}\bigr)\Bigr)$$
- Before the first anchor, extrapolate using `first`'s slope anchored at `first.gt_start`; at or after `last.sm_end`, extrapolate using `last`'s slope anchored at **`last.gt_end`**.
- If an SM has only a single anchor (no segments), extrapolate from that anchor using `fallback_rate`.

---

## 19.4 Multi-GPU / Cross-Node Timeline Alignment (`align_trace_clocks()`)

On a single GPU, `SR_GLOBALTIMER` is unified across all SMs. In **8-GPU NVLink or multi-node distributed inference**, however, each GPU has its own hardware `globaltimer` oscillator with a distinct offset relative to other devices.

`align_trace_clocks()` in [aiket/analysis/decode.py](../../aiket/analysis/decode.py#L190) uses host-side anchor timestamps captured by the injector (`host_launch_*_ns` and `host_sync_*_ns`) to align multi-rank traces onto one shared timeline (controlled via `aiket merge --align auto|global_timer|none`):

| Mode / Resolved Strategy | Trigger Condition | Offset Formula & Semantics |
| :--- | :--- | :--- |
| **`host_sync`** (`auto` primary) | Every rank has a positive `host_sync`, and the computed maximum bracket slack satisfies `max_slack <= 50 ms` (note: in the current implementation, missing or negative slacks also pass; callers should ensure valid non-empty captures with `host_launch <= host_sync`) | Checks whether the `hostname` set has size 1 to pick single-node (`CLOCK_MONOTONIC_RAW`) vs. multi-node (`CLOCK_REALTIME`, relying on NTP/PTP synchronization); anchors each GPU's end timestamp `hi_ns` to `host_sync`, then shifts all ranks so the earliest estimated start sits at `0 ns` |
| **`launch_start`** (`auto` safe fallback) | Missing valid `host_sync`, or `max_slack > 50 ms` (`50 ms` is a policy threshold preventing wide brackets from introducing large alignment error) | Subtracts each rank's own `lo_ns`, aligning every rank's start to `0 ns` for side-by-side phase-duration comparison |
| **`global_timer`** | User explicitly passes `--align global_timer` | Subtracts the global minimum `lo_ns` across all ranks (valid only on systems with hardware-synchronized `globaltimer`s) |
| **`none`** | User explicitly passes `--align none` | Zero offset for all ranks; preserves raw device nanosecond timestamps verbatim |

Alongside alignment, `combined_phase_statistics()` ([decode.py:299](../../aiket/analysis/decode.py#L299)) aggregates over the ranks containing each phase and, whenever the minimum per-rank median is `> 0`, computes the 3-decimal cross-GPU straggler ratio **`straggler_ratio = round(max(rank_median_ns) / min(rank_median_ns), 3)`**—immediately exposing the slowest GPU holding back an AllReduce or MoE dispatch.

---

## 19.5 Hands-On Lab (CPU Only)

> Prerequisite: Run from the repository root with Python `>= 3.10`.

Let's construct two representative stress cases:
1. **SM anchors spanning both a 32-bit wrap boundary and a mid-flight DVFS frequency drop (2.0 GHz → 1.0 GHz)**:
   - Anchor 0: `sm = 0xFFFF_FC00`, `gt = 10_000 ns`;
   - Anchor 1: `sm = 0x0000_03D0` (crosses the `2^32` boundary, advancing `+2000` cycles), `gt = 11_000 ns` (**`0.5 ns/cyc` = 2.0 GHz**);
   - Anchor 2: `sm = 0x0000_0BA0` (advancing another `+2000` cycles), `gt = 13_000 ns` (throttled to **`1.0 ns/cyc` = 1.0 GHz**);
   We calibrate the midpoint of segment 0 (`0xFFFF_FFE8`, pre-wrap), the midpoint of segment 1 (`0x0000_07B8`, post-wrap), and the interval `[0xFFFF_FFE8, 0x0000_07B8]` straddling the wrap boundary.
2. **Multi-rank `align_trace_clocks()`**: Compare tight host brackets (`max_slack = 8 µs` → resolves to `host_sync`) against loose brackets (`slack ≈ 89 ms > 50 ms` → automatically falls back to `launch_start`).

```python
from aiket.calibration import AnchorCalibrator, ClockAnchor
from aiket.decode import align_trace_clocks

anchors = [
    ClockAnchor(sm_clock=0xFFFF_FC00, global_ns=10_000),
    ClockAnchor(sm_clock=0x0000_03D0, global_ns=11_000),  # +2000 cyc, +1000 ns -> 0.5 ns/cyc (2.0 GHz)
    ClockAnchor(sm_clock=0x0000_0BA0, global_ns=13_000),  # +2000 cyc, +2000 ns -> 1.0 ns/cyc (1.0 GHz)
]
cal = AnchorCalibrator(anchors)
# Sample A: 0xFFFF_FFE8 (exactly +1000 cyc after anchor 0 -> expected 10_500 ns)
# Sample B: 0x0000_07B8 (exactly +1000 cyc after anchor 1 -> expected 12_000 ns)
ns_a = cal.to_global_ns(0xFFFF_FFE8)
ns_b = cal.to_global_ns(0x0000_07B8)
s_ns, e_ns = cal.calibrate_interval(0xFFFF_FFE8, 0x0000_07B8)
print(f"rates={[round(s.ns_per_cycle, 3) for s in cal.segments]} | ns_a={ns_a} | ns_b={ns_b} | interval=({s_ns}, {e_ns}) dur={e_ns - s_ns}ns")

def fake_rank(rank: int, lo: int, hi: int, h_launch: int, h_sync: int) -> dict:
    return {
        "kernel": "demo", "clock_bounds": {"min_ts_ns": lo, "max_ts_ns": hi},
        "launch_meta": {
            "rank": rank, "device": rank, "hostname": "node0",
            "host_launch_monotonic_ns": h_launch, "host_sync_monotonic_ns": h_sync,
        },
    }

tight = align_trace_clocks([
    fake_rank(0, 1000, 5000, 1_000_000, 1_010_000),  # slack = 6 us
    fake_rank(1, 9000, 14000, 1_002_000, 1_015_000), # slack = 8 us, finishes 5 us later
], align="auto")
loose = align_trace_clocks([
    fake_rank(0, 1000, 5000, 1_000_000, 90_000_000), # slack ~ 89 ms > 50 ms
    fake_rank(1, 9000, 14000, 1_002_000, 90_005_000),
], align="auto")
print(f"tight -> resolved={tight['align_resolved']} | starts={[r['aligned_start_ns'] for r in tight['ranks']]}")
print(f"loose -> resolved={loose['align_resolved']} | starts={[r['aligned_start_ns'] for r in loose['ranks']]}")
```

Expected output:

```text
rates=[0.5, 1.0] | ns_a=10500 | ns_b=12000 | interval=(10500, 12000) dur=1500ns
tight -> resolved=host_sync | starts=[0, 4000]
loose -> resolved=launch_start | starts=[0, 0]
```

Look closely at the `tight` line: even though Rank 1's hardware `globaltimer` is offset by `8000 ns`, host `CLOCK_MONOTONIC_RAW` sync endpoints show that Rank 1 finished `5000 ns` later while running `1000 ns` longer (`5000 ns` vs. `4000 ns`), so `host_sync` estimates Rank 1's relative start at **`4000 ns`**. Once `max_slack` exceeds the `50 ms` policy threshold (`≈ 89 ms`), `auto` automatically falls back to `launch_start`.

---

## Summary & Next Chapter

This chapter unpacked AIKET's complete calibration pipeline—from 26/32-bit per-SM local cycle counters to unified single-GPU nanoseconds, and onward to multi-GPU distributed timelines.

Now that every event has an accurate absolute nanosecond timestamp, the final piece is decoding hundreds of thousands of warp events from raw binary `trace.bin` in hundreds of milliseconds, pairing intervals, computing quantiles, and streaming native Perfetto `.pftrace` protobufs with **zero third-party dependencies**. Next chapter: [20 Compact Binary Storage, Zero-Dependency Protobuf `.pftrace` Rendering & Multi-GPU Merge](20-compact-binary-pftrace-and-merge.md).
