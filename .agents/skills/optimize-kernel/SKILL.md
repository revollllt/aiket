---
name: optimize-kernel
description: Use AIKET to investigate per-warp GPU kernel timing, CTA/SM balance, async pipelines, and version/reference diffs without compiler intrusion.
---

# Optimize GPU Kernels with AIKET

## 1. Choose the Right Tool First

| Question | Tool |
| :--- | :--- |
| Roofline, occupancy, register spills, L2/HBM bandwidth, coalescing, bank conflicts | **NCU / benchmark** (start here for macro bottlenecks) |
| Active vs. idle CTAs, SM balance, co-residency, tail skew, warp roles, async overlap, cross-warp waits, diff vs. reference | **AIKET** |

Always keep the unmodified production binary (`U.cubin`) for correctness checks and final timing.

## 2. Three-Tier Capture Workflow

Start at the lowest-friction level that answers your question:

- **Level 0 — Zero-edit auto-profile** (any unmodified CUDA, CUTLASS, Triton, CuTe DSL, or closed-source cubin):
  ```bash
  aiket trace --kernel NAME --auto -o OUT -- ./workload      # runtime splice
  aiket trace --cubin U.cubin --auto -o OUT -- ./workload    # offline splice
  aiket trace --kernel NAME --auto cta -o OUT -- ./workload  # CTA lifetimes only (0 interior probes)
  ```
  `--auto` selects `skeleton` (main-loop ranges). `--capacity` defaults to 1024 records per warp for `--auto skeleton` and 128 otherwise. For an offline preview, run `aiket trace --cubin U.cubin --auto --dry-run -o OUT`. If a static-allocation kernel has 0 free GPRs, try `--extra-registers 2` and check `GPR Δ` in `fidelity`.
- **Level 1 — Write markers once** (your own CUDA C++ kernel with `AIKET_START("phase", iter)` / `AIKET_END("phase")` / `AIKET_POINT("pt")`):
  ```bash
  aiket trace --cubin U.cubin --source kernel.cu --out-dir OUT --dry-run
  aiket trace --cubin U.cubin --source kernel.cu --out-dir OUT -- ./workload
  ```
  Default `--backend sass` preserves unmodified `U.cubin` (`+0` GPR) and skips compiler-hoisted pre-barrier setup on straight-line paths. If you need complex C++ payload expressions or fast exploratory tracing, opt into `--backend source` (with `--nvcc-command` or `--compile-commands`) and note its recompiled-schedule perturbation. For template-heavy builds needing deterministic anchoring on clean `U.cubin`, compile a companion `M.cubin` with `-DAIKET_ENABLE=1 -lineinfo` and pass `--marked M.cubin`.
- **Level 2 — Explicit sites & line ranges** (surgical inspection):
  Use `--range NAME=[FILE:]START[@OCC]-END[@OCC]` on its own or with `--mark` and `--sync`. Do not combine these flags with `--source`. A reviewed `--sites sites.json` is also a standalone option.

## 3. Read, Visualize, and Compare

```bash
aiket show OUT                                   # Fidelity banner + phase latencies + CTA work + tail
aiket show OUT --pipeline                        # Measured SM-cycle ASCII pipeline (--cta X,Y,Z|tail)
aiket compare BASELINE_OUT CANDIDATE_OUT         # Side-by-side diff (or --json for structured diff)
aiket report OUT -o OUT/report.html              # Interactive timeline + SM-cycle swimlane
aiket export OUT -o OUT/trace.pftrace            # Perfetto binary timeline
```

1. **Trust `fidelity` first**: check line 1 (`ok` / `caution` / `incomplete`), backend (`standalone_sm_clock` vs `source_sm_clock`), GPR delta, shifted sites, unmatched/overflow/wrap counts, ambiguous 26/32-bit clocks, mixed-SM CTAs, and fallback calibration segments. Increase `--capacity` if truncated (`--sync` uses 2 slots each).
2. **Diagnose top-down**: check `cta_work` (active vs. idle CTAs, SM balance, co-residency, equal-work tail peers) → `launch_tail` & `visit_dynamics` → `show --pipeline` (overlap & gaps) → `aiket compare` against baseline or reference.
3. **Drill down when needed**: click a report interval and run `aiket show OUT --select "$TOKEN" --peers W`; for cross-warp producer/consumer waits and slot reuse, pass `--async-plan plan.json` to `show`/`report`/`export` (see [GETTING_STARTED.md](../../../GETTING_STARTED.md#async-waits-and-slot-reuse)); use `aiket.load_trace("OUT", cta=(0, 0, 0))["ranges"]` (fields: `name`, `warp_in_cta`, `duration_sm_cycles`) for raw Python interval rows.

## 4. Validate & Harden

- Change one variable at a time. Verify numerical equivalence and warmed, order-swapped timing on **uninstrumented `U`**; report **latency (µs), TFLOPS, and MFU** with measurement scope.
- If AIKET refuses a site, consult [docs/isa_notes/](../../../docs/isa_notes/README.md), isolate a minimal CPU reproducer, generalize by ISA/CFG invariant (never by kernel name, PC, register, or shape), and add CPU regression tests before GPU verification.
