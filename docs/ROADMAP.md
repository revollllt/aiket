# AIKET Roadmap

Engineering-first roadmap focused on making AIKET a fast, reliable, everyday
profiler for Coding Agents and GPU kernel engineers.

The [event profiling plan](EVENT_PROFILING_PLAN.md) describes declared
events, a shared test and capture wrapper, and validation in Perfetto.

The [interactive report plan](REPORT_PLAN.md) covers GPU → SM → CTA → warp
navigation, instruction and dependency inspection, and evaluation.

The [low-perturbation instrumentation plan](LOW_PERTURBATION_PLAN.md)
describes the experimental SM90 writeback schedules and how to test
whether local execution and optimization decisions remain stable.
The [probe register experiments](PROBE_REGISTER_PLAN.md#h100-results)
compare separate scratch lifetimes with small register increases at equal
CTA capacity. Automatic growth is experimental and limited to direct
launches with an occupancy query. Immediate +0 remains the default.

The [WGMMA execution plan](WGMMA_EXECUTION_PLAN.md) describes how to test
Tensor Core timing estimates against hardware activity and show execution
bounds alongside the measured warp timelines.

## Current focus · measurement fidelity

Can an engineer trust the interval and the optimization decision it suggests?

1. Decode the original word once. Keep raw control bits separate from
   [operand reuse and scheduling marks](isa_notes/sm90.md#interpreting-scheduling-marks).
   The [denvdis tables](DENVDIS_PLAN.md) supply labels. Generated register
   effects remain an independent check.
2. Follow pending CTA barriers along the original control flow. Repeat
   with the actual probe stores to locate waits that recording could move.
3. Show those paths beside the selected SASS instruction, its register
   sources, execution class, scoreboard dependencies and clock location.
4. Test warp issue priority with controlled competition and isolated
   changes to existing marks. Keep Tensor Core grant order unknown.

Measure local changes at fixed probe sites, including sparse controls.
Check optimization rankings against repeated uninstrumented runs.

## Research directions for kernel optimization

**Which observations help an engineer or agent choose the next optimization?**
In the [Omokage profiler ablation, §5.10.1](https://arxiv.org/pdf/2611.39217v1#page=10),
63 pairs passed both evaluations and used Nsight tools in the profiler-enabled
run. Of these, 23 improved and 22 regressed by more than 10%. Agents chose
when to profile. These counts cannot establish causality or predict how
AIKET will perform.

The [glossary](wiki/99-glossary.md) ([中文](wiki/99-glossary.zh.md)) defines
the measurements available today. The priorities below are proposals.

| Priority | Question | Evidence and next step |
| --- | --- | --- |
| P0 | Do two ranges represent the same computation? | [Comparison](../aiket/views/compare.py) matches phase names. In a CPU example, prepending `IMAD.WIDE` to `LDG → FADD → FFMA → STG` moved the floating-point operations from `body_arith_0` to `body_arith_1`. Check boundaries, instructions and work per visit before reporting a phase delta. Flag uncertain matches. |
| P0 | Which CTAs performed the work of interest? | [CTA diagnostics](../aiket/analysis/diagnostics.py) group peers by range count. Show which sites a CTA reached and state the denominator for SM activity. A trace with only one SM active throughout can report 100% of its observed peak. |
| P0 | How much recording capacity does a short kernel need? | In a synthetic SM90 cubin with two arithmetic instructions and an exit, one range needed two records per warp. The default 1,024-slot buffer reserved 8,232 bytes per warp. Use a smaller buffer when control flow proves a bound on visits. Measure storage and runtime effects separately. |
| P1 | Does instrumentation change the performance ranking? | A previous paired GPU comparison reversed the ordering of two candidates with four probes. Compare uninstrumented timings against multiple probe placements and densities, with repeated measurements and reversed execution order. |
| P1 | Which dependencies delay completion? | Use [observed waits and buffer reuse](../aiket/analysis/async_trace.py) to distinguish late producer issue from delayed consumer release. Report missing dependencies. Test critical-path hypotheses by changing one dependency at a time. |
| P1 | Where does a candidate diverge from a faster reference? | Compare work distribution, pipeline startup, repeated iterations and final CTA exits on matched inputs. Report the difference in uninstrumented latency separately. Overlapping waits cannot be added to estimate recoverable time. |

**Longer term (P2).** Estimate remaining optimization potential only where
the workload, dependencies and resource limits support a quantitative bound.
Validate each estimate against a controlled change on the GPU.

To evaluate these proposals, give independent sessions the same starting
kernel, inputs and optimization budget. Vary which profiler information they
receive. Track time to the first usable trace, the change selected and
correctness on held-out inputs. Measure final performance on uninstrumented
binaries. Report tool use separately from the outcome of the optimization.

---

## Milestone 1: Architecture Reset & Codebase Cleanup (done)

**Goal**: Align repository structure, docs, and code with the v2 5-layer
architecture and remove unused research/legacy weight.

- Archive `aiket/hw/` + `tools/calibrate_sm90/` at tag `archive/hw-model-v1` and
  legacy official IKET compatibility (`restore.py`, `pipeline.py`, `native.py`,
  `cute.py`, `aiket_iket_compat.cuh`, `include/aiket/graph.hpp`, legacy IKET
  examples) at tag `archive/official-iket-compat`.
- Remove uncommitted `aiket/counters.py` and `tools/cupti/` (keep hardware
  counters delegated to NCU).
- Extract pure trace-derived diagnostics (`WarpLifetime`, `VisitDynamics`,
  `MeasuredSpan`, `align_group_iterations`, launch tail / clock coverage
  summaries) into core `aiket/analysis/diagnostics.py`, breaking all core imports from
  `aiket/hw/`.
- Retain and consolidate `--backend source` (`aiket/instrumentation/source.py`), offline async
  wait analysis (`aiket/analysis/async_trace.py`), interactive HTML report
  (`aiket/views/report.py`), and CUPTI injector improvements.
- Update `AGENTS.md`, `README.md`, `GETTING_STARTED.md`, and `pyproject.toml`.

**Exit gate**: Zero `aiket/hw/` or legacy IKET code in main package; all CPU
unit tests pass; clean independent code review.

---

## Milestone 2: Agent-First Diagnostics, Real-Cycle Pipeline & Compare (done)

**Goal**: Make every capture immediately actionable in one command without
custom glue scripts.

**Delivered in M2**

- Summary schema 2 adds fidelity warnings, CTA activity, SM load,
  peak co-residency and equal-range-count tail peers. The new diagnostics
  add about 1 KB on the FA3 example. Total `summary.json` size varies with
  existing phase statistics and per-warp `visit_dynamics` evidence.
- `aiket show CAPTURE --pipeline` renders a representative CTA in measured
  cycles. The offline HTML report adds interactive cycle windows and site
  inspection alongside its calibrated timeline.
- `aiket show CAPTURE --async-plan plan.json` summarizes wait components by
  track and warp, including observed slot reuse.
- `aiket compare BASELINE CANDIDATE` reports signed launch, tail and phase
  differences with fidelity warnings. Use `--json` for structured output.

**Exit gate**: Verified offline against real H100/H20 captures (FA3, cuDNN,
FlashMLA, dual-slot async kernels) plus full CPU regression tests.

---

## Milestone 3: Frictionless Tracing UX (Auto-Profile & Structural Anchoring) (done)

**Delivered in M3**

- `aiket trace` uses discoverable AIKET markers or selects SASS ranges
  in offline cubins and intercepted modules. The default can remove
  conflicting ranges before launch. `--auto` forces the skeleton layout.
  `--auto cta` captures
  warp lifetimes, SM co-residency and launch tail with zero interior probes.
- `aiket show --brief` reports per-rank coverage, exit spacing and peers
  with matching site counts per local warp. `--work-sites` changes the
  grouping on a single raw capture. Async queries can reference individual
  visits from their summaries.
- Line and macro anchors account for same-loop barriers. The preview explains
  skipped setup, explicit occurrence overrides and `barrier_line_leak` warnings.
  Missing-line diagnostics include nearby opcodes and region counts.
- CPU checks cover path replay and lifetime-only exports. Offline validation
  covers the two previously misplaced Attention anchors and binary splicing
  on six Hopper cubins. Native perturbation measurements remain in M4.

**Follow-up after review** — Update the one-page agent guide for choosing
NCU, auto-profile, named markers and `compare`.

---

## Milestone 4: Real-World Validation & Hardening (done)

**Delivered in M4**

- Live validation covered MLA decode across all tracing modes on SM120
  (RTX 5090) and SM90 (H100), plus CUDA Graph stress, FlashAttention-3 D=128
  BF16, and vLLM Triton Fused MoE on SM90 (H100).
- Controlled blind Coding-Agent dogfooding ran on three targets (SM120 Causal
  FlashAttention: `889.09 us -> 299.38 us`, `77.29 -> 229.54 TFLOPS`, 2.97x;
  SM120 Warp-Specialized GEMM: `770.45 us -> 575.15 us`,
  `178.39 -> 238.96 TFLOPS`, 1.34x; SM90 H100 Triton Fused MoE baseline
  `182.46 us / 188.31 TFLOPS` diagnosed from `--auto` with optimized kernel
  passing reference checks on H100).
- Hardened from real silicon and dogfooding edge cases: static `libstdc++`
  ABI isolation and atomic injector caching, proven `CUkernel` handle
  resolution, signed `SGXT`/`USGXT` static decode, per-barrier `BSSY`/`BSYNC`
  isolation across shared compiler math helpers, procedure-aware multi-caller
  loop discovery, inlined `barrier_line_leak` and `BAR.SYNC.DEFER_BLOCKING`
  audits, clean CLI errors, and updated agent skill guidance.

**Goal**: Validate end-to-end value on complex async/warp-specialized kernels
where NCU alone falls short, and harden splicer/UX edge cases found in practice.

- Run controlled dogfooding with real Coding Agents on 2–3 complex targets
  (warp-specialized Attention, persistent/fused async kernels, reference-vs-draft
  optimization).
- Track first-try profiling success rate, agent diagnosis accuracy, and
  uninstrumented GPU performance (latency in µs, TFLOPS, MFU).
- Distill recurring edge cases into deterministic rules and CPU regression tests.
