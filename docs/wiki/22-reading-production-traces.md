# 22 Production Trace Walkthroughs: Reading FA3, FlashMLA & KDA Like an Expert

> Language: **English** | [中文](22-reading-production-traces.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Learn to diagnose GPU kernels directly from timeline visuals like a performance engineer—dissecting four real production LLM kernel traces from this repository (FlashAttention-3, FlashMLA Dense, and FlashMLA Sparse FP8 on H100, plus Kimi KDA Triton on SM120), mastering pipeline staggering, producer bottlenecks, cross-wave HBM tail latency, site-accuracy verification via static SASS audits and hardware cycle floors, `unmatched` / `overflow` troubleshooting, and quantifying inter-phase gaps programmatically in Python.
>
> **Assets & Source**: [docs/images/](../images/), [aiket/placement/lines.py](../../aiket/placement/lines.py), [aiket/analysis/decode.py](../../aiket/analysis/decode.py), [aiket/views/show.py](../../aiket/views/show.py)

---

## 22.1 The Four-Step Method for Reading an AIKET Warp Timeline

When opening a multi-warp timeline (or loading `trace.pftrace` in the Perfetto UI), resist zooming into individual blocks immediately. Follow a macro-to-micro **four-step reading workflow**:

1. **Start with the outer span and gray base bars (`warp_lifetime`)**: `warp_lifetime` comes from entry/exit anchors and shows which warps stayed active or exited early. Note that to verify instrumentation perturbation, always compare **matched whole-kernel timings** against uninstrumented `Stock U`—never compare a single representative CTA's lifetime against full-launch duration.
2. **Inspect marked-interval coverage across warpgroups (above and below the horizontal dividers)**: Colored bars represent **instrumented observation intervals**; gray gaps can mean barrier waits/idle time, or they can hold uninstrumented compute or synchronization. When one warpgroup's marked intervals run nearly back to back while a dependent downstream warpgroup sits mostly gray, that forms a **primary bottleneck hypothesis** (final attribution still requires confirming source-level dependencies and running matched A/B measurements).
3. **Zoom into 3–5 steady-state iterations**: Vertically align adjacent warpgroups—do Tensor Core phases (teal/blue) genuinely overlap with ALU/SFU phases (purple `max`, orange `exp`)? Which stage sets the per-iteration cadence?
4. **Examine prologue/epilogue and cross-SM spread**: Check whether iteration 0 suffers cold-cache inflation, how much time epilogue `final_rescale` writeback consumes, and whether local wave-handoff gaps or per-SM long tails appear across SMs.

Let's apply these four steps to four real production LLM kernels in this repository (measured numbers correspond to the screenshots in [docs/images/](../images/) and archived summaries in [GETTING_STARTED.md](../../GETTING_STARTED.md)).

---

## 22.2 Case 1: H100 FlashAttention-3 Forward (`H=64, D=128`, Causal BF16)

A canonical Llama-3 70B / Qwen-72B prefill shape (`B=1, S=4096, H=64, D=128`, 2,048 dynamic causal Q-tiles saturating all 132 H100 SMs, 12 warps per CTA = 1,584 active warps). AIKET captured all 5 statically audited phases matching Official IKET 1-to-1 over **`809,984`** dynamic ranges with **`GPR 168 → 168 (+0)`, `Unmatched = 0`, `max_abs_diff = 0.0`** (5-run median GPU kernel span `409.2 µs` vs. sandwiched Stock `U` 30-iter CUPTI median `393.5 µs`, `+4.0%`, vs. Official IKET `432.0 µs`, `+9.8%` in the same job; `Effective SM clock = 1678.6 MHz`, with per-phase cycle-vs-ns median internal agreement within `≤ 0.13%`):

![H100 FlashAttention-3 Forward All-12-Warp Timeline](../images/trace_fa3_fwd_h100.png)

Three textbook microarchitectural phenomena jump off the screen:

1. **Producer warpgroup (`WG0 W0–W3`) structure**: After executing `USETMAXREG.DEALLOC 24` (Chapter 12) to shed registers, `W1–W3` exit early (leaving `W1–W3` nearly blank), leaving **`W0` alone dedicated to issuing async TMA K/V loads** (slate-blue bars, median `1,295 ns` / `2,174 cyc`, anchored inside all three unrolled Lane-0-only blocks to avoid `W0` sub-warp divergence).
2. **Variable lengths across dynamic causal Q-tiles**: Representative CTA `#59` (`SM29`) clearly shows 16 magenta vertical bands (`final_rescale`, launch-wide p50 `850 ns` / `1,428 cyc`), each marking a Q-tile completing `1/L` normalization and TMA-O writeback; because of the causal mask, KV block counts vary dynamically per Q-tile, producing widely varying tile durations.
3. **Clean 2-WG ping-pong staggering and cross-barrier `MUFU.EX2` pipelining (bottom zoom `176.2..186.0 µs`)**: In clean `U.cubin`, `nvcc` software-pipelines the 66 steady-state `MUFU.EX2` instructions across `WARPGROUP.DEPBAR.LE` (`13` inside `softmax_online`, orange `309 ns` / `518 cyc ≥ 104` floor; `53` inside `pv_wait_rescale`, blue `488 ns` / `819 cyc ≥ 424` floor). While `WG1` (`W4–W7`) runs those two softmax/rescale phases, `WG2` (`W8–W11`) executes `qk_pv_wgmma` on Tensor Cores (teal `530 ns` / `889 cyc`), swapping roles cleanly on the next beat. Right after Tile #5's pink `final_rescale` finishes around `181.7 µs`, `W0` launches TMA K/V prefetch for Tile #6 around `182.6 µs`.

---

## 22.3 Case 2: H100 FlashMLA Dense Decode (`B=32, Q=1, H=128, KV=8192`)

A typical DeepSeek-V3/R1 serving decode batch (4,096 64-token KV blocks saturating 132 H100 SMs, 8 warps per CTA = `WG0 W0–W3` + `WG1 W4–W7`). AIKET captured 128,000 fine-grained intervals at **`GPR 240 → 240 (+0)`, `+3.5%` (`128.5 µs` GPU span vs. `124.1 µs` Stock `U` CUPTI), `Unmatched = 0`, `Effective SM clock = 1756.1 MHz`**:

![H100 FlashMLA Dense All-8-Warp Timeline](../images/trace_flashmla_dense_h100.png)

The bottom representative-CTA `(1,0,54)` zoom (`110.5..124.7 µs`, final 3 KV iterations + epilogue) shows:
- **Tight dual-WG steady-state cadence**: This representative CTA runs 31 KV rounds (`~3.6 µs` each). Both `WG0` and `WG1` cycle through `QK WGMMA` (`1.84 / 2.14 µs`) → `softmax_max` (`185 / 247 ns`) → `softmax_exp` (`193 / 236 ns`, `339 / 416 cyc`, both passing the `34 × 8 = 272 cyc` H100 SFU floor) → `PV WGMMA` (blue, `395 / 647 ns`), with `WG1`'s `softmax_exp` overlapping `WG0`'s `PV WGMMA` and barrier sync cleanly.
- **Split-KV epilogue role divergence**: At `120.6 µs` both warpgroups enter `final_rescale` (magenta; launch-wide p50 is `1,351 ns`). In the shown representative CTA, `WG1` finishes register normalization in ~`0.98 µs`, while `WG0 W0–W1` additionally handle split-KV partial output and LSE writeback, lasting ~`3.76 µs`.

---

## 22.4 Case 3: H100 FlashMLA Sparse FP8 (`B=16, Q=1, S=32768, top-k=2048`)

DeepSeek-V3.2 `2×1`-Cluster sparse FP8 decode kernel (132 SMs × 12 warps = 1,584 warps, `GPR 168 → 168 (+0)`, single-capture GPU span `35.2 µs` vs. `34.4 µs` Stock `U` CUPTI median `+2.6%`, `Unmatched = 0`, `Effective SM clock = 1811.5 MHz`, per-phase cycle-vs-ns median internal agreement within `≤ 0.33%`):

![H100 FlashMLA Sparse FP8 All-12-Warp Timeline](../images/trace_flashmla_sparse_h100.png)

This trace is a textbook illustration of **forming a primary bottleneck hypothesis quickly**:
- **`WG2` (`W8–W11`) `wg2_prepare_kv` runs back to back**: Slate-blue `wg2_prepare_kv` blocks (from the 6 `LDG.E.128` sparse gathers through FP8 dequantization and SMEM write) tile continuously at a median of `2.64 µs` per block, dominating almost the entire iteration cadence.
- **`WG0` (`W0–W3`) and `WG1` (`W4–W7`) show wide gray gaps**: `WG0`'s marked phase medians (`QK 707 ns` + `max 185 ns` + `exp 191 ns` [`346 cyc ≥ 272` floor] + `PV 343 ns`) sum to ~`1.43 µs`, leaving an estimated **`~1.2 µs`** unmarked gap against `WG2`'s cadence (consistent with waiting on `bar_k_local_ready`); `WG1`'s marked `peer_pv` takes ~`506 ns`, with the remaining ~81% falling in unmarked gaps.
- **Actionable optimization hypothesis**: Combined with the source-level producer-consumer dependency where `WG0`/`WG1` wait on `WG2` for KV data, this timeline pins `WG2`'s FP8 gather/dequant path (alongside the trailing `3.46 / 2.55 µs` split-KV `final_rescale`) as the **highest-leverage optimization candidate** for this workload—far more promising than micro-tuning `WG0` softmax or `WG1` PV first (net speedup must still be confirmed via matched A/B benchmarks).

---

## 22.5 Case 4: SM120 Kimi KDA Triton Decode (255 GPRs, Zero Source Edits)

This trace proves AIKET splices cleanly even into a **Triton decode specialization sitting at the 255-GPR hardware ceiling** without touching a line of source (`B=64, H=8, HV=8, K=128, V=128`, 2,048 warps across 156 SMs on RTX PRO 6000D, 16,384 events, `0` unmatched; note: the `regs=238` KDA cubin mentioned in Chapter 21's ISA notes is a separate compiled specialization):

![SM120 Kimi KDA Triton Timeline](../images/trace_kda_triton_sm120.png)

Two macro/micro patterns stand out:
- **Multi-CTA residency and local handoff gaps**: Multiple CTAs reside on each SM; local wave transitions exhibit ~`0.4 µs` launch gaps (note that some subsequent CTAs start while `SM17 S0`'s first CTA is still executing).
- **Pronounced `state_load` tail latency**: Capture summaries show `state_load` (teal) has a p50 of `3.54 µs`, yet spikes to **`9.36 µs`** on `SM17 S0` (~2.6× median), whereas `state_store` (light blue) has a p50 of just `622 ns` (this contrast may reflect HBM read contention vs. L2 write-buffer absorption; confirming the exact hardware mechanism requires hardware performance counters).

---

## 22.6 Verifying Site Accuracy: Static Opcode Audit + Hardware Cycle-Floor Cross-Check

Before attributing performance to any phase, answer a more fundamental question first: **"Did the interval you timed actually contain the work you think it did?"** Following AIKET's Code-as-Policy split, site verification combines a **pre-capture deterministic static audit (Code)** with a **post-capture hardware cycle-floor cross-check (Semantic / Agent)**:

### Step 1: Pre-Capture Deterministic Audit (Code) — `--dry-run` Static SASS Range Check

Regardless of whether sites come from `--range`, `--source`, `--marked`, or a manually/Agent-edited `--sites sites.json`, running `--dry-run` executes `audit_site_ranges()` ([aiket/placement/ranges.py](../../aiket/placement/ranges.py#L38)) and prints `Static SASS ranges [start_pc, end_pc)` at the bottom of the preview:

```text
Static SASS ranges [start_pc, end_pc)
  qk_wgmma [0x1200, 0x1640)  instructions=68  HGMMA=8 WARPGROUP.DEPBAR.LE=1
  softmax_exp [0x1780, 0x1a00)  instructions=40  MUFU.EX2=16
  tma_issue [0x0900, 0x0940)  instructions=4  UTMALDG=2
    WARNING : Static range contains async issue instructions with no synchronization or wait. Timing may capture only issue latency, before the operations complete.
```

Check three things before touching the GPU:
1. **Non-empty increasing bounds**: `(non-increasing, empty) instructions=0` means the endpoints inverted—fix `@OCC` or `sites.json` first.
2. **Expected core opcodes live inside `[start_pc, end_pc)`**: a phase labeled `softmax_exp` with `MUFU.EX2=0`, or `qk_wgmma` with zero `HGMMA`/`QGMMA`, indicates the compiler moved the core instructions outside your static anchors or you picked the wrong `@OCC`.
3. **No unintended async-without-wait warnings**: if a range contains `HGMMA`, `QGMMA`, `UTMALDG`, `UTMASTG`, `UTMAREDG`, `UBLKCP`, `UBLKRED`, or `LDGSTS` without any sync/wait opcode (`WARPGROUP.DEPBAR*`, `BAR`, `BSYNC`, `WARPSYNC`, `SYNCS`, `DEPBAR`, `LDGDEPBAR`, `MEMBAR`, `FENCE`, `UCGABAR_WAIT`, `ACQBULK`), the timing likely measures async issue latency rather than completion (note that this is an opcode-presence check: any recognized sync opcode in the span suppresses the warning without proving ordering or completion of a specific async op).

### Step 2: Post-Capture Hardware Cycle-Floor Cross-Check (Semantic / Agent)

Once GPU capture finishes, cross-check each phase's measured `p50_cycles` (from decoded SM clock-counter deltas, shown in `summary.json` and the `p50 cyc` column of `aiket show`) against the **hardware physical throughput floor** of the instructions actually executed along that phase's path:

- **Canonical worked example (H100 SM90 SFU `MUFU.EX2`)**: On H100 (SM90), each SM has 4 SMSPs, and each SMSP has only 4 SFU (XU) pipelines. Because a 32-thread warp issues to a single SMSP, executing 1 `MUFU.EX2` instruction across a full active 32-lane warp has a pure throughput physical floor of **`32 / 4 = 8 cycles`** (before applying an `8K` floor, verify the **dynamic** executed count `K`, active lane mask, sampled warp cohort, and completion-bounded endpoints—and adjust for architectures with different SFU widths). Once you confirm that every execution runs `K` full-warp `MUFU.EX2` instructions (e.g., `K = 16`), its physical cycle floor is at least `8K = 128 cycles`.
- **Hard veto gate (`measured_cycles < theoretical_floor`)**: Whenever measured `p50_cycles` falls **below** the verified physical throughput floor, **never conclude that the phase is "fast" or proceed to performance attribution**. First double-check your floor model and cohort assumptions, then diagnose these four measurement defects and repair `sites.json` (or capture settings) before attributing anything:
  1. **Missed/hoisted instructions**: the compiler moved core instructions before `start_pc` or after `end_pc`;
  2. **Wrong `@OCC` region**: a source line split into multiple unrolled/inlined regions and the selected one contains only scalar/address setup;
  3. **Issue measured instead of completion**: async Tensor Core / TMA instructions lack their matching `WARPGROUP.DEPBAR.LE` / barrier wait inside `[start_pc, end_pc)`;
  4. **SM clock-counter wrap or cycle-to-ns calibration error**: if raw `p50_cycles` is implausibly low, check whether an ultra-long span wrapped the 26-bit SM counter without `--sync` anchors; if `p50_cycles` is sound while converted `ns` looks off, inspect `effective_sm_clock_mhz`.

> **Real H100 Audit Lessons (`MUFU.EX2` Pipelining & `BAR.SYNC.DEFER_BLOCKING`)**: Auditing our own H100 production traces immediately caught two subtle site-boundary pitfalls: (1) FA3 `U.cubin` software-pipelines its 66 `MUFU.EX2` ops across `WARPGROUP.DEPBAR.LE` as `13 + 53`; stopping `softmax_exp` at `DEPBAR` yielded only `~195 cyc` (violating `64 × 8 = 512 cyc`), exposing that `80%` of `exp2` actually lived in the downstream phase; (2) in FlashMLA Sparse, starting `wg1_peer_pv` right after `BAR.SYNC.DEFER_BLOCKING` (before the subsequent `LDS`) yielded a `2.74 µs` median, whereas moving the start past the `LDS` consumer yielded `506 ns`—consistent with `BAR.SYNC.DEFER_BLOCKING` deferring barrier blocking until the shared-memory access rather than stalling at the barrier PC itself.

---

## 22.7 Field Troubleshooting Cheat Sheet: Diagnosing Anomalous Metrics

| Symptom | Common Root Cause & Exact Semantics | Diagnosis & Fix |
| :--- | :--- | :--- |
| **`measured_cycles < theoretical_floor`** | Measured `p50_cycles` violates the verified hardware throughput floor (e.g., `< 8 cycles` per dynamically executed full-warp `MUFU.EX2` on H100): caused by hoisted/missed instructions, wrong `@OCC`, async issue without wait, or 26-bit SM-counter wrap (note: `effective_sm_clock_mhz` affects `ns` conversion, not raw cycle deltas) | 1. Re-verify floor assumptions (dynamic count, active lanes, warp cohort) and inspect `Static SASS ranges` in `--dry-run` for key opcode counts and async-without-wait warnings.<br>2. Check `nvdisasm` and repair `sites.json` (or `@OCC`) so all intended compute and wait opcodes fall inside `[start_pc, end_pc)`.<br>3. Add `--sync` anchors on ultra-long spans to prevent 26-bit wrap (check `effective_sm_clock_mhz` if only `ns` looks wrong). **Do not attribute performance until the floor check passes.** |
| **`Unmatched > 0`** | Start/end sites straddle a conditional branch (e.g., `start` outside `if (cond)`, `end` inside `if (cond)`), or `ring` wraparound overwrote earlier endpoints of open ranges (potentially leaving **multiple** unmatched endpoints) | 1. Run `aiket trace --dry-run` to inspect basic blocks and `@OCC` regions for start/end PCs.<br>2. Move both `start` and `end` inside the same branch or after a common reconvergence point.<br>3. For complete untruncated comparisons, **never treat a wrapped `ring` capture as full history**—switch to `stop` mode and size `--capacity` for the full slot count. |
| **`Overflow warps > 0`** | In `stop` mode, a warp's used slots reached **`used >= capacity`** (even filling to exact capacity triggers the warning; note that the device probe does not halt writes—exceeding `capacity` overwrites into the neighboring slab!) | Tally peak slots per warp at 1 slot per range endpoint, 1 slot per `mark`, and **2 slots** per `sync`, then raise `--capacity` with headroom (e.g., `512` / `4096`) and re-capture. |
| **`ring_wrapped_warps > 0` (even if `overflow_warps == 0`)** | In `ring` mode, the cursor wrapped at least once and overwrote the oldest history | Only the most recent ring window survives, not the full execution; if you need total event counts or first-vs-last iteration comparisons, switch to `stop` mode with sufficient capacity. |
| **A phase shows near-zero or suspiciously short duration** | The compiler hoisted loop-body work above the source line, or the line split into multiple `@OCC` regions and you selected an address-calc-only `@1` | Inspect `Static SASS ranges`, `At PC`, and `Prev` SASS in `--dry-run` output to verify that start/end PCs truly bracket `HGMMA` / `MUFU.EX2` / `UTMALDG` compute instructions, and select the right `@OCC` region. |
| **Exported `.pftrace` is huge and sluggish in the browser** | Expanding millions of events across all 132 SMs stresses browser rendering | Check `cta_summary.median_cta` in `summary.json`, then run `aiket export out_dir -o cta.pftrace --cta X,Y,Z` to export only a representative CTA (vastly smaller and snappy to inspect in Perfetto UI). |

---

## 22.8 Hands-On Lab (CPU Only)

> Prerequisite: Run from the repository root with Python `>= 3.10`.

Let's write a compact "marked-interval coverage & inter-round gap diagnostic script": build a synthetic binary `trace.bin` reproducing Case 3's pattern (`W0` consumer works `1,400 ns` per round with `1,100 ns` gaps; `W1` producer runs `2,500 ns` per round with only `30 ns` gaps), decode it via `StandaloneScan` + `collect_trace(detailed=True)`, **sort and merge overlapping intervals first**, and compute each warp's **Marked Coverage % (`marked_cov`)** and median inter-round gap (this lab validates the statistics logic on synthetic data):

```python
import statistics
from aiket.decode import collect_trace
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan

def tag(clk: int, site_id: int) -> int:
    return ((clk << 6) & 0xFFFFFFFF) | site_id

def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged

cap = 8
slab = HEADER.size + cap * RECORD.size
buf = bytearray(2 * slab)  # 1 CTA x 2 warps: W0=consumer, W1=producer (1000 MHz -> 1 cyc = 1 ns)

# W0 (consumer): 3 marked rounds, 1400 ns each, separated by 1100 ns gaps
HEADER.pack_into(buf, 0, 1000, 1000, 0, 8600, 8600, 0)
w0_events = [(1100, 1), (2500, 2), (3600, 1), (5000, 2), (6100, 1), (7500, 2)]
for i, (t, sid) in enumerate(w0_events):
    RECORD.pack_into(buf, HEADER.size + i * RECORD.size, tag(t, sid), i // 2)

# W1 (producer): 3 back-to-back marked rounds, 2500 ns each, separated by only 30 ns gaps
HEADER.pack_into(buf, slab, 1000, 1000, 0, 8600, 8600, 0)
w1_events = [(1050, 3), (3550, 4), (3580, 3), (6080, 4), (6110, 3), (8580, 4)]
for i, (t, sid) in enumerate(w1_events):
    RECORD.pack_into(buf, slab + HEADER.size + i * RECORD.size, tag(t, sid), i // 2)

report = {
    "kernel": "producer_consumer_diag",
    "warp_header_bytes": 32, "warp_record_bytes": 8,
    "capacity_per_warp": cap, "warp_slab_bytes": slab, "overflow_mode": "stop",
    "sites": [
        {"site_id": 1, "name": "consumer_compute", "phase": "start"},
        {"site_id": 2, "name": "consumer_compute", "phase": "end"},
        {"site_id": 3, "name": "producer_prepare", "phase": "start"},
        {"site_id": 4, "name": "producer_prepare", "phase": "end"},
    ],
}

scan = StandaloneScan(bytes(buf), report, grid=(1, 1, 1), block=(64, 1, 1))
detailed = collect_trace(scan, detailed=True)

for w in (0, 1):
    life = next(x for x in detailed["warp_lifetimes"] if x["warp_in_cta"] == w)["duration_ns"]
    rs = [r for r in detailed["ranges"] if r["warp_in_cta"] == w]
    merged = merge_intervals([(r["start_ns"], r["end_ns"]) for r in rs])
    covered = sum(e - s for s, e in merged)
    gaps = [b[0] - a[1] for a, b in zip(merged, merged[1:])]
    gap_p50 = int(statistics.median(gaps)) if gaps else 0
    print(f"W{w} ({rs[0]['name']:16s}) | marked_cov={covered:4d}/{life} ns ({100*covered/life:5.1f}%) | gap_p50={gap_p50:4d} ns (gaps={gaps})")
```

Expected output:

```text
W0 (consumer_compute) | marked_cov=4200/7600 ns ( 55.3%) | gap_p50=1100 ns (gaps=[1100, 1100])
W1 (producer_prepare) | marked_cov=7470/7600 ns ( 98.3%) | gap_p50=  30 ns (gaps=[30, 30])
```

On this synthetic workload, a handful of lines merges intervals and cleanly quantifies that `W1` reaches `98.3%` marked coverage (`gap_p50 = 30 ns`), while `W0` experiences `1,100 ns` unmarked gaps between rounds.

---

## Summary & Next Chapter

Through four real production LLM kernel traces and a 10-line gap-diagnostic script, you have seen how cleanly AIKET's structured outputs lend themselves to programmatic analysis.

The final chapter, [23 Code-as-Policy: Automated Kernel Optimization & Rule-Hardening Loops with Coding Agents](23-agent-optimization-loop.md), details how to connect these capabilities to Coding Agents such as Codex or Claude Code—both to optimize production kernels automatically and to evolve AIKET itself under the engineering discipline of `AGENTS.md` and `SKILL.md`.
