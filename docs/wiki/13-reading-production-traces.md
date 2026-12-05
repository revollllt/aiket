# 13 Reading Production Traces: FA3, FlashMLA & KDA

> Language: **English** | [中文](13-reading-production-traces.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Read multi-warp timelines like a performance engineer—dissecting four live production LLM kernels from this repository (FlashAttention-3, FlashMLA Dense, and FlashMLA Sparse FP8 on H100, plus Kimi KDA Triton on SM120) to spot pipeline staggering, producer starvation, cross-wave tail latency, and common anomalies (`unmatched`, `overflow`).
> **Assets**: [docs/images/](../images/), [GETTING_STARTED.md](../../GETTING_STARTED.md)

---

## 13.1 Four Anchors for Reading Any AIKET Warp Timeline

When you open a multi-warp plot or inspect `trace.pftrace` in Perfetto UI, do not get lost in dense colored bars. Follow the same **four-step macro-to-micro scan**:

1. **Check the outer span and gray lifetime bars first**: Which warps stay active, which exit early, and how close is total duration to Stock `U`?
2. **Compare busy vs. idle ratios across Warpgroups (above and below the horizontal dividers)**: Is one team packed 100% solid while another shows wide gray gaps (waiting on barriers or data)?
3. **Zoom into 3–5 steady-state iterations**: Line up neighboring warpgroups vertically—do Tensor Core phases (cyan/blue) genuinely stagger against ALU/SFU phases (purple `max`, orange `exp`)?
4. **Inspect the head and tail (cold start and `final_rescale`)**: Is iteration 0 noticeably longer (cold cache miss), and how much of total runtime goes to epilogue writeback?

Let's apply these four steps to four real production traces checked into this repository.

---

## 13.2 Case 1: H100 FlashAttention-3 Forward (`H=64, D=128`, Causal BF16)

This is a representative Llama-3 70B / Qwen-72B prefill shape (`B=1, S=4096, H=64, D=128`, 2,048 dynamic causal Q-tiles saturating all 132 H100 SMs, 12 warps/CTA = 1,584 active warps). AIKET captured all six phases with **`GPR 168 → 168 (+0)`, `Unmatched = 0`, `max_abs_diff = 0.0`** (`417.2 µs` vs. Stock `U` `393.8 µs`, `+5.9%`):

![H100 FlashAttention-3 Forward all-12-warp timeline](../images/trace_fa3_fwd_h100.png)

Three textbook microarchitectural patterns jump right off the figure:

1. **Producer warpgroup (`WG0 W0–W3`) shape**: `W1–W3` exit immediately after releasing registers via `USETMAXREG.DEALLOC 24` (leaving `W1–W3` nearly blank), while **`W0` alone issues asynchronous TMA K/V loads** (slate-blue blocks, median `1327 ns`).
2. **16 dynamic causal Q-tiles of varying lengths**: Sixteen magenta vertical bands (`final_rescale`, median `938 ns`) mark each Q-tile's `1/L` normalization and TMA-O writeback; because of causal masking, dynamic tile scheduling assigns progressively different KV-block counts to each tile.
3. **2-WG ping-pong staggering (bottom zoom `180..189 µs`)**: While `WG1` (`W4–W7`) runs `softmax_max` (purple `199 ns`) + `softmax_exp` (orange `116 ns`) + `pv_wait_rescale` (blue `491 ns`), `WG2` (`W8–W11`) executes `qk_pv_wgmma` on Tensor Cores (cyan `566 ns`); on the next beat they swap cleanly. At `186 µs`, as Tile #5 finishes `final_rescale`, `W0` immediately prefetches TMA K/V for Tile #6.

---

## 13.3 Case 2: H100 FlashMLA Dense Decode (`B=32, Q=1, H=128, KV=8192`)

A production DeepSeek-V3/R1 decode batch (4,096 64-token KV blocks saturating all 132 H100 SMs, 8 warps/CTA = `WG0 W0–W3` + `WG1 W4–W7`). AIKET recorded 128,000 fine-grained ranges at **`GPR 240 → 240 (+0)`, `+4.7%` overhead (`130.3 µs` vs. `124.5 µs`), `Unmatched = 0`**:

![H100 FlashMLA Dense all-8-warp timeline](../images/trace_flashmla_dense_h100.png)

Zooming into the last three KV iterations plus epilogue (`111.5..125.8 µs`) reveals:
- **Tight dual-WG steady-state cadence**: Each CTA executes 31 KV-block iterations (`~3.6 µs`/iter). `WG0` and `WG1` each run `QK WGMMA` (`1.82 / 2.04 µs`) → `softmax_max` (`233 / 230 ns`) → `softmax_exp` (`205 / 293 ns`) → `PV WGMMA` (`1.07 / 0.71 µs`), with `WG1`'s `softmax_exp` overlapping `WG0`'s `PV WGMMA`.
- **Split-KV epilogue asymmetry**: Entering `final_rescale` (magenta) at `122.1 µs`, `WG1` finishes register normalization in `862 ns`, while `WG0 W0–W1` also handles split-KV partial output and LSE writeback for `3.23 µs`.

---

## 13.4 Case 3: H100 FlashMLA Sparse FP8 (`B=16, Q=1, S=32768, top-k=2048`)

DeepSeek-V3.2 Cluster `2×1` sparse FP8 decode kernel (132 SMs × 12 warps = 1,584 warps, `GPR 168 → 168 (+0)`, `+2.9%` overhead `35.3 µs` vs. `34.3 µs`, `Unmatched = 0`):

![H100 FlashMLA Sparse FP8 all-12-warp timeline](../images/trace_flashmla_sparse_h100.png)

This trace is a textbook demonstration of **spotting a structural bottleneck on sight**:
- **`WG2` (`W8–W11`) is 100% saturated**: Slate-blue `wg2_prepare_kv` (sparse FP8 index gather + dequantization) runs back-to-back at `2.56 µs` per block, dictating the entire loop cadence.
- **`WG0` (`W0–W3`) and `WG1` (`W4–W7`) sit mostly gray**: `WG0`'s entire compute pass (`QK 709 ns` + `max 175 ns` + `exp 289 ns` + `PV 275 ns`) totals only `1.45 µs`, leaving it blocked on `bar_k_local_ready` for **`~1.1 µs`** every iteration; `WG1` only runs `511 ns` of `peer_pv` and stays **idle ~79% of the time**.
- **Immediate optimization takeaway**: For this workload, micro-optimizing `WG0` softmax or `WG1` PV barely moves end-to-end latency. The real lever is shrinking `WG2`'s FP8 gather/dequantize path (and the trailing `3.31 µs` split-KV `final_rescale`).

---

## 13.5 Case 4: SM120 Kimi KDA Triton Decode (255 GPR, Zero Source Edits)

This trace demonstrates zero-edit splicing into a **255-GPR hardware-limit Triton kernel** (`B=64, H=8, HV=8, K=128, V=128`, 2,048 warps across 156 SMs on RTX PRO 6000D, 16,384 events, `0` unmatched):

![SM120 Kimi KDA Triton timeline](../images/trace_kda_triton_sm120.png)

Two clear macro + micro issues stand out:
- **2-wave residency (`Wave 0 → Wave 1`)**: Eight CTAs reside per SM across two waves with an `~0.4 µs` inter-wave launch gap.
- **Severe HBM read tail**: `state_load` (cyan) has a `3.54 µs` median, yet spikes to **`9.36 µs`** on `SM17 S0` (nearly `2.7×` the median), stretching the whole wave finish time—whereas `state_store` (light blue) hits L2 write-back in `622 ns`.

---

## 13.6 Troubleshooting Cheat Sheet: Common Anomalies

| Symptom | Typical Root Cause | Diagnosis & Fix |
| :--- | :--- | :--- |
| **`Unmatched > 0`** | Start and end straddle a conditional branch (e.g., `start` outside `if (cond)`, `end` inside), or ring wrap clipped one pair | 1. Run `aiket trace --dry-run` to inspect basic blocks and `@OCC` regions;<br>2. Place both `start` and `end` inside the same branch or after the same reconvergence point;<br>3. Under `--overflow-mode ring`, a single clipped pair at the wrap boundary is expected |
| **`Overflow warps > 0`** | Under default `--overflow-mode stop`, per-warp events exceeded `--capacity` | Estimate `2 × iterations + marks + 2 × syncs` per warp and raise `--capacity` (e.g., `512` / `4096`), or use `--overflow-mode ring` for unbounded loops |
| **A phase duration looks near-zero or suspiciously short** | Compiler hoisted loop body code ahead of the line, or split the line across `@OCC` regions and `@1` only covers address setup | Inspect `At PC` and `Prev` SASS in `--dry-run` to verify the interval truly wraps `HGMMA` / `MUFU.EX2` / `UTMALDG`, and switch to the right `@OCC` |
| **Full-GPU `.pftrace` feels heavy in browser** | Exporting all 132 SMs × 2M events makes browser pan/zoom sluggish | Read `cta_summary.median_cta` in `summary.json`, then export one representative CTA with `aiket export out_dir -o cta.pftrace --cta X,Y,Z` (tens of milliseconds, ~100 KB, silky smooth in Perfetto UI) |

---

## Summary & Next Chapter

Across four production kernels, you saw how colored timelines and idle gaps translate directly into concrete optimization plans.

Going one step further: because AIKET's `summary.json` is ~3 KB with a fixed schema and `aiket.load_trace(cta=...)` pulls any CTA in ~10 ms, can we wire this "diagnose → propose edit → verify" cycle into an automated Coding Agent loop? [Chapter 14: Automated Kernel Optimization Loops with Coding Agents](14-agent-optimization-loop.md) covers that architecture and its non-negotiable engineering guardrails.
