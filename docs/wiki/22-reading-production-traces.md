# 22 Production Trace Walkthroughs: Reading FA3, FlashMLA & KDA Like an Expert

> Language: **English** | [中文](22-reading-production-traces.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Learn to diagnose GPU kernels directly from timeline visuals like a performance engineer—dissecting four real production LLM kernel traces from this repository (FlashAttention-3, FlashMLA Dense, and FlashMLA Sparse FP8 on H100, plus Kimi KDA Triton on SM120), mastering pipeline staggering, producer bottlenecks, cross-wave HBM tail latency, `unmatched` / `overflow` troubleshooting, and quantifying inter-phase gaps programmatically in Python.
>
> **Assets & Source**: [docs/images/](../images/), [aiket/decode.py](../../aiket/decode.py), [aiket/show.py](../../aiket/show.py)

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

A canonical Llama-3 70B / Qwen-72B prefill shape (`B=1, S=4096, H=64, D=128`, 2,048 dynamic causal Q-tiles saturating all 132 H100 SMs, 12 warps per CTA = 1,584 active warps). AIKET captured all 6 phases with **`GPR 168 → 168 (+0)`, `Unmatched = 0`, `max_abs_diff = 0.0`** (whole-kernel latency `417.2 µs` vs. Stock `U` `393.8 µs`, only `+5.9%`):

![H100 FlashAttention-3 Forward All-12-Warp Timeline](../images/trace_fa3_fwd_h100.png)

Three textbook microarchitectural phenomena jump off the screen:

1. **Producer warpgroup (`WG0 W0–W3`) structure**: After executing `USETMAXREG.DEALLOC 24` (Chapter 12) to shed registers, `W1–W3` exit early (leaving `W1–W3` nearly blank), leaving **`W0` alone dedicated to issuing async TMA K/V loads** (slate-blue bars, median `1,327 ns`).
2. **Variable lengths across 16 dynamic causal Q-tiles**: Sixteen magenta vertical bands (`final_rescale`, median `938 ns`) are clearly visible, each marking a Q-tile completing `1/L` normalization and TMA-O writeback; because of the causal mask, KV block counts vary dynamically per Q-tile, producing widely varying tile durations.
3. **Clean 2-WG ping-pong staggering (bottom zoom `180..189 µs`)**: While `WG1` (`W4–W7`) runs `softmax_max` (purple `199 ns`) + `softmax_exp` (orange `116 ns`) + `pv_wait_rescale` (blue `491 ns`), `WG2` (`W8–W11`) executes `qk_pv_wgmma` on Tensor Cores (teal `566 ns`); on the next beat they swap roles cleanly. Meanwhile, right after Tile #5's pink `final_rescale` finishes around `184.8 µs`, `W0` launches TMA K/V prefetch for Tile #6 around `186 µs`.

---

## 22.3 Case 2: H100 FlashMLA Dense Decode (`B=32, Q=1, H=128, KV=8192`)

A typical DeepSeek-V3/R1 serving decode batch (4,096 64-token KV blocks saturating 132 H100 SMs, 8 warps per CTA = `WG0 W0–W3` + `WG1 W4–W7`). AIKET captured 128,000 fine-grained intervals at **`GPR 240 → 240 (+0)`, `+4.7%` overhead (`130.3 µs` vs. `124.5 µs`), `Unmatched = 0`**:

![H100 FlashMLA Dense All-8-Warp Timeline](../images/trace_flashmla_dense_h100.png)

The bottom representative-CTA zoom (`111.5..125.8 µs`, final 3 KV iterations + epilogue) shows:
- **Tight dual-WG steady-state cadence**: This representative CTA runs 31 KV rounds (`~3.6 µs` each). Both `WG0` and `WG1` cycle through `QK WGMMA` (`1.82 / 2.04 µs`) → `softmax_max` (`233 / 230 ns`) → `softmax_exp` (`205 / 293 ns`) → `PV WGMMA + rescale` (blue, `1.07 / 0.71 µs`), with `WG1`'s `softmax_exp` overlapping `WG0`'s `PV WGMMA + rescale` cleanly.
- **Split-KV epilogue role divergence**: At `122.1 µs` both warpgroups enter `final_rescale` (magenta; launch-wide p50 is `866 ns`). In the shown representative CTA, `WG1` finishes register normalization in ~`862 ns`, while `WG0 W0–W1` additionally handle split-KV partial output and LSE writeback, lasting ~`3.23 µs`.

---

## 22.4 Case 3: H100 FlashMLA Sparse FP8 (`B=16, Q=1, S=32768, top-k=2048`)

DeepSeek-V3.2 `2×1`-Cluster sparse FP8 decode kernel (132 SMs × 12 warps = 1,584 warps, `GPR 168 → 168 (+0)`, `+2.9%` overhead `35.3 µs` vs. `34.3 µs`, `Unmatched = 0`):

![H100 FlashMLA Sparse FP8 All-12-Warp Timeline](../images/trace_flashmla_sparse_h100.png)

This trace is a textbook illustration of **forming a primary bottleneck hypothesis quickly**:
- **`WG2` (`W8–W11`) `wg2_prepare_kv` runs back to back**: Slate-blue `wg2_prepare_kv` blocks (FP8 sparse-index gather + dequantization) tile continuously at a median of `2.56 µs` per block, dominating almost the entire iteration cadence.
- **`WG0` (`W0–W3`) and `WG1` (`W4–W7`) show wide gray gaps**: `WG0`'s marked phases (`QK 709 ns` + `max 175 ns` + `exp 289 ns` + `PV 275 ns`) sum to ~`1.45 µs`, leaving roughly **`1.1 µs`** of gap per round around `bar_k_local_ready`; `WG1` spends only ~`511 ns` in `peer_pv`, with the remaining ~79% in unmarked gaps.
- **Actionable optimization hypothesis**: Combined with the source-level producer-consumer dependency where `WG0`/`WG1` wait on `WG2` for KV data, this timeline pins `WG2`'s FP8 gather/dequant path (alongside the trailing `3.31 µs` split-KV `final_rescale`) as the **highest-leverage optimization candidate** for this workload—far more promising than micro-tuning `WG0` softmax or `WG1` PV first (net speedup must still be confirmed via matched A/B benchmarks).

---

## 22.5 Case 4: SM120 Kimi KDA Triton Decode (255 GPRs, Zero Source Edits)

This trace proves AIKET splices cleanly even into a **Triton decode specialization sitting at the 255-GPR hardware ceiling** without touching a line of source (`B=64, H=8, HV=8, K=128, V=128`, 2,048 warps across 156 SMs on RTX PRO 6000D, 16,384 events, `0` unmatched; note: the `regs=238` KDA cubin mentioned in Chapter 21's ISA notes is a separate compiled specialization):

![SM120 Kimi KDA Triton Timeline](../images/trace_kda_triton_sm120.png)

Two macro/micro patterns stand out:
- **Multi-CTA residency and local handoff gaps**: Multiple CTAs reside on each SM; local wave transitions exhibit ~`0.4 µs` launch gaps (note that some subsequent CTAs start while `SM17 S0`'s first CTA is still executing).
- **Pronounced `state_load` tail latency**: Capture summaries show `state_load` (teal) has a p50 of `3.54 µs`, yet spikes to **`9.36 µs`** on `SM17 S0` (~2.6× median), whereas `state_store` (light blue) has a p50 of just `622 ns` (this contrast may reflect HBM read contention vs. L2 write-buffer absorption; confirming the exact hardware mechanism requires hardware performance counters).

---

## 22.6 Field Troubleshooting Cheat Sheet: Diagnosing Anomalous Metrics

| Symptom | Common Root Cause & Exact Semantics | Diagnosis & Fix |
| :--- | :--- | :--- |
| **`Unmatched > 0`** | Start/end sites straddle a conditional branch (e.g., `start` outside `if (cond)`, `end` inside `if (cond)`), or `ring` wraparound overwrote earlier endpoints of open ranges (potentially leaving **multiple** unmatched endpoints) | 1. Run `aiket trace --dry-run` to inspect basic blocks and `@OCC` regions for start/end PCs.<br>2. Move both `start` and `end` inside the same branch or after a common reconvergence point.<br>3. For complete untruncated comparisons, **never treat a wrapped `ring` capture as full history**—switch to `stop` mode and size `--capacity` for the full slot count. |
| **`Overflow warps > 0`** | In `stop` mode, a warp's used slots reached **`used >= capacity`** (even filling to exact capacity triggers the warning; note that the device probe does not halt writes—exceeding `capacity` overwrites into the neighboring slab!) | Tally peak slots per warp at 1 slot per range endpoint, 1 slot per `mark`, and **2 slots** per `sync`, then raise `--capacity` with headroom (e.g., `512` / `4096`) and re-capture. |
| **`ring_wrapped_warps > 0` (even if `overflow_warps == 0`)** | In `ring` mode, the cursor wrapped at least once and overwrote the oldest history | Only the most recent ring window survives, not the full execution; if you need total event counts or first-vs-last iteration comparisons, switch to `stop` mode with sufficient capacity. |
| **A phase shows near-zero or suspiciously short duration** | The compiler hoisted loop-body work above the source line, or the line split into multiple `@OCC` regions and you selected an address-calc-only `@1` | Inspect `At PC` and `Prev` SASS in `--dry-run` output to verify that start/end PCs truly bracket `HGMMA` / `MUFU.EX2` / `UTMALDG` compute instructions, and select the right `@OCC` region. |
| **Exported `.pftrace` is huge and sluggish in the browser** | Expanding millions of events across all 132 SMs stresses browser rendering | Check `cta_summary.median_cta` in `summary.json`, then run `aiket export out_dir -o cta.pftrace --cta X,Y,Z` to export only a representative CTA (vastly smaller and snappy to inspect in Perfetto UI). |

---

## 22.7 Hands-On Lab (CPU Only)

> Prerequisite: Run from the repository root with Python `>= 3.10`.

Let's write a compact "marked-interval coverage & inter-round gap diagnostic script": build a synthetic binary `trace.bin` reproducing Case 3's pattern (`W0` consumer works `1,400 ns` per round with `1,100 ns` gaps; `W1` producer runs `2,500 ns` per round with only `30 ns` gaps), decode it via `StandaloneScan` + `collect_trace(detailed=True)`, **sort and merge overlapping intervals first**, and compute each warp's **Marked Coverage % (`marked_cov`)** and median inter-round gap (this lab validates the statistics logic on synthetic data):

```python
import statistics
from aiket.decode import HEADER, RECORD, StandaloneScan, collect_trace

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
