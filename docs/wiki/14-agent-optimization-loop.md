# 14 Automated Kernel Optimization Loops with Coding Agents

> Language: **English** | [中文](14-agent-optimization-loop.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand how AIKET's Code-as-Policy architecture pairs with Coding Agents (Codex, Claude Code, etc.)—both for **optimizing production GPU kernels automatically** and for **distilling newly discovered edge-case rules back into AIKET**—while enforcing strict engineering guardrails around accuracy, generality, and honest measurement.
> **Source**: [AGENTS.md](../../AGENTS.md), [.agents/skills/optimize-iket/SKILL.md](../../.agents/skills/optimize-iket/SKILL.md), [aiket/decode.py](../../aiket/decode.py)

---

## 14.1 Why Traditional Profilers Are Hard for Coding Agents to Consume

Teams trying to hook `nsys` or `ncu` directly into a Coding Agent for autonomous kernel tuning quickly hit three walls:

1. **Context explosion**: A full Chrome Trace JSON for one production kernel easily runs `500 MB – 1 GB`—far too large for an agent context window; truncating the first 100 lines only surfaces cold-start noise.
2. **Metrics disconnected from source**: Hardware counters from `ncu` (such as `smsp__warp_issue_stalled_wait`) cannot tell an agent directly whether line 246 (`softmax`) or line 486 (FP8 dequantization) is stalling the loop.
3. **Ad-hoc agent-written SASS is brittle**: Asking an LLM to hand-edit SASS for one kernel breaks as soon as input shape, compiler version, or register count shifts by one.

AIKET is designed natively around **agent-friendly contracts** that solve all three problems:

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │                 AIKET × Coding Agent Closed Loop                    │
  │                                                                     │
  │  (1) Place Probes      (2) Low-Perturbation Run   (3) Low-Token Triage
  │  Agent reads source/   aiket trace --dry-run      Agent reads ~3 KB
  │  nvdisasm, emits   ──► confirms PC & payload  ──► summary.json first;
  │  --range / sites       captures trace.bin         calls load_trace()
  │         ▲                                         for 1 CTA if needed
  │         │                                                 │         │
  │         │              (5) Strict Regression Gate (4) Edit & Generalize
  │         └────────────  Matched vs. Stock U    ◄── Tune kernel source/
  │                        accuracy + latency check   schedule, or distill
  │                                                   general SASS rules
  └─────────────────────────────────────────────────────────────────────┘
```

---

## 14.2 Three Low-Token Interfaces Built for Agents

AIKET makes "machine-readable, tiny by default, drill down on demand" its primary contract:

### Interface 1: `summary.json` (~3 KB, fits directly in agent context)

Written automatically on every `aiket trace` / `aiket profile` run, carrying all structured evidence needed for first-pass triage in roughly **800–1,000 tokens**:
- Global health: `active_warps`, `anchored_sms`, `unmatched_events`, `overflow_warps`, `effective_sm_clock_mhz`;
- Per-phase latency distribution: `phase_stats` (`count`, `min_ns`, `p50_ns`, `p95_ns`, `max_ns`, `p50_cycles`);
- Representative CTA anchor: `cta_summary.median_cta` and `cta_summary.median_sm`;
- Tail-latency anchors: `top_slowest` (exact SM, CTA, Warp, Payload, and cycle counts for the slowest Top-K instances).

### Interface 2: `aiket.load_trace(out_dir, cta=..., sm=...)` (~10 ms selective drill-down)

Once `summary.json` flags a blocked warpgroup or an outlier SM, the agent never needs to parse two million events—five lines of Python pull only the outlier CTA or `median_cta`:

```python
import json, aiket

summary = json.loads(open("sparse_out/summary.json").read())
cta = summary["cta_summary"]["median_cta"]
t = aiket.load_trace("sparse_out", cta=cta, include_events=False)

# Measure idle gap between consecutive WG0 qk_gemm iterations
w0_qk = [r for r in t["ranges"] if r["warp_in_cta"] == 0 and r["name"] == "wg0_qk_gemm"]
gaps = [(b["start_ns"] - a["end_ns"]) for a, b in zip(w0_qk, w0_qk[1:])]
print(f"WG0 QK-to-QK turn gap p50 = {sorted(gaps)[len(gaps)//2]:.0f} ns")
```

### Interface 3: `aiket trace --dry-run` (Zero-GPU Source ↔ SASS Pre-Flight)

Before reserving GPU time, the agent runs `--dry-run` on CPU and checks `At PC`, `Prev`, `enclosing_loops`, and inferred `Payload` registers to catch:
- Start/end sites accidentally placed across diverging branches (which would cause `Unmatched > 0`);
- Unrolled or split source lines producing multiple `@1/@2/@3` regions;
- Any unexpected register growth instead of `GPR X → X (+0)`.

---

## 14.3 Two Complementary Loops: Tuning Kernels vs. Evolving AIKET

In day-to-day engineering, Coding Agents pair with AIKET in two distinct loops:

### Loop A: Automated Tuning of Your CUDA / CUTLASS / Triton Kernel

When asking an agent to optimize a custom FlashMLA or Triton decode kernel, a reliable prompt structure looks like this:

```text
Goal: Reduce kernel latency without losing numerical accuracy (max_abs_err <= 1e-3).
Constraints:
1. Run `aiket trace --dry-run` first to verify QK / softmax_max / softmax_exp / PV / final_rescale
   boundaries, confirming Unmatched = 0 and GPR +0.
2. Capture a baseline trace, read `summary.json` (and inspect inter-warp gaps via
   `aiket.load_trace(cta=median_cta)`), write a timestamp-backed bottleneck diagnosis first,
   and only then propose code edits.
3. After each edit, run a matched comparison on the same GPU:
   - Numerical check against Stock U
   - Pure GPU kernel latency (CUPTI / warmed-up CUDA Events, excluding profiler I/O)
   - If the gain does not beat measurement noise, revert the edit and record the negative result.
```

In Chapter 13's FlashMLA Sparse example, reading `summary.json` immediately shows `wg2_prepare_kv = 2561 ns` dominating `wg0` (`1448 ns` total) and `wg1_peer_pv` (`511 ns`). The agent skips pointless `WG0` softmax tweaks and targets `WG2` FP8 memory coalescing, prefetch depth, and dequantization scheduling directly.

### Loop B: Code-as-Policy — Evolving AIKET's Own Generic Splicer

When a new kernel or compiler version triggers an explicit AIKET refusal (such as the real H100 FA3 `D=128` case `ValueError: Unsupported predicate destination at 0x9fe0: VOTEU.ANY UR8, UPT, PT`), AIKET's agent skill ([.agents/skills/optimize-iket/SKILL.md](../../.agents/skills/optimize-iket/SKILL.md)) enforces a four-step loop:

1. **Isolate the minimal reproducer**: Run `nvdisasm -c` to inspect the exact instruction (`VOTEU.ANY UR8, UPT, PT`) and verify its true register read/write semantics (writes uniform ballot `UR8` and uniform predicate `UPT`).
2. **Distill a general rule—never special-case**: Implement instruction-family decoding in [aiket/isa/sm90.py](../../aiket/isa/sm90.py) and [aiket/operands.py](../../aiket/operands.py). **Never dispatch by kernel name, fixed PC, input shape, or hardcoded register number** ([AGENTS.md](../../AGENTS.md)).
3. **Lock in CPU unit tests**: Add variants (`VOTEU.ANY UR8, UPT, PT`, `VOTEU.ALL UR12, UP2, P3`, `VOTEU.ANY UP1, !P4`) to [tests/test_dependency_models.py](../../tests/test_dependency_models.py).
4. **Verify end to end on silicon**: Re-splice the full production kernel and confirm `max_abs_diff = 0.0`, `Unmatched = 0`, and `+0` GPR on hardware.

---

## 14.4 Five Guardrails That Keep Agent Loops Honest

Distilled from [AGENTS.md](../../AGENTS.md) and [SKILL.md](../../.agents/skills/optimize-iket/SKILL.md), hold these five red lines whenever an agent runs GPU optimization loops:

1. **Separate pure GPU kernel time from host/profiler overhead**: `aiket profile`'s CUPTI callback issues `cuMemsetD8Async` before each launch. Always measure "did my optimization speed up the kernel?" on **uninstrumented Stock `U`** via CUPTI Activity or warmed-up CUDA Events—never mix buffer zeroing into kernel timings.
2. **Never waive ambiguous matches or unmatched events**: Whenever `trace --marked` flags `needs_review` or a run reports `Unmatched > 0`, fix the site plan first; never let an agent drop ranges or ignore overflows to make numbers look cleaner.
3. **Keep observation semantics matched**: Before/after phase comparisons must measure the same boundary semantics (e.g., both ending at `WARPGROUP.DEPBAR.LE` completion, never comparing issue time against wait-completion time).
4. **Keep only proven general rules in the product repo**: Failed, no-benefit, or single-case experimental tweaks belong outside the main repository.
5. **Report verification tiers honestly**: Clearly distinguish static inspection, CPU unit tests, live numerical checks, and matched live latency measurements—never present a CPU smoke test as a silicon performance claim.

---

## Summary & Appendix

This chapter showed how AIKET's ~3 KB `summary.json`, ~10 ms `load_trace()`, zero-GPU `--dry-run`, and Code-as-Policy discipline enable reliable, low-token, regression-checked Coding Agent optimization loops.

Whenever you encounter an unfamiliar abbreviation or low-level GPU term anywhere in the handbook, look it up in [99 GPU Low-Level & AIKET Glossary](99-glossary.md).
