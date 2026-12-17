# AIKET Roadmap

Engineering-first roadmap focused on making AIKET a fast, reliable, everyday
profiler for Coding Agents and GPU kernel engineers.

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
  summaries) into core `aiket/diagnostics.py`, breaking all core imports from
  `aiket/hw/`.
- Retain and consolidate `--backend source` (`aiket/source.py`), offline async
  wait analysis (`aiket/async_trace.py`), interactive HTML report
  (`aiket/report.py`), and CUPTI injector improvements.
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

- `aiket trace --auto` discovers balanced work and synchronization ranges
  from SASS in offline cubins and intercepted modules. `--auto cta` captures
  warp lifetimes, SM co-residency and launch tail with zero interior probes.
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
