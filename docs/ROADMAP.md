# AIKET Roadmap

Engineering-first roadmap focused on making AIKET a fast, reliable, everyday
profiler for Coding Agents and GPU kernel engineers.

---

## Milestone 1: Architecture Reset & Codebase Cleanup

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

## Milestone 2: Agent-First Diagnostics, Real-Cycle Pipeline & Compare

**Goal**: Make every capture immediately actionable in one command without
custom glue scripts.

- Extend `aiket/diagnostics.py` with:
  - **Fidelity & Health Banner** (backend mode, unmatched/overflow counts, clock
    fit health, site audit warnings, perturbation notices).
  - **CTA & SM Work Distribution** (launched vs. active/productive CTAs, SM load
    skew, co-residency, equal-work tail comparison).
  - **Real-Cycle Pipeline Quantization** (measured SM cycles -> compact ASCII
    strip for agents + interactive HTML swimlane in `aiket report`).
  - **Cross-Warp Wait Attribution** (slot/generation producer-consumer-release
    wait chains surfaced directly in summaries when present).
- Add `aiket compare <trace_a> <trace_b>` for side-by-side comparison of two
  versions or a candidate vs. reference implementation.
- Keep `summary.json` compact (~2–4 KB) and additively versioned.

**Exit gate**: Verified offline against real H100/H20 captures (FA3, cuDNN,
FlashMLA, dual-slot async kernels) plus full CPU regression tests.

---

## Milestone 3: Frictionless Tracing UX (Auto-Profile & Structural Anchoring)

**Goal**: Eliminate line-number guessing failures and silent probe misplacement.

- Add `aiket/auto_sites.py` and `aiket trace --auto` (Level 0): zero source
  edits; captures CTA lifetimes and automatically discovers SASS main-loop,
  barrier (`BAR.SYNC`/`MBARRIER`), and async compute/memory boundaries.
- Harden Level 1 (`AIKET_START`/`AIKET_END`) resolution with structural SASS
  checks that flag or refuse probes that silently land across barriers or omit
  async waits, while exposing clean candidate anchors.
- Rewrite `.agents/skills/optimize-kernel/SKILL.md` into a concise 1-page agent
  decision guide (when to use NCU vs. AIKET Level 0 / Level 1 / `compare`).

**Exit gate**: Accurate automatic site discovery and zero silent cross-barrier
misplacements on previously failing Attention cubins and standard fixtures.

---

## Milestone 4: Real-World Validation & Hardening

**Goal**: Validate end-to-end value on complex async/warp-specialized kernels
where NCU alone falls short, and harden splicer/UX edge cases found in practice.

- Run controlled dogfooding with real Coding Agents on 2–3 complex targets
  (warp-specialized Attention, persistent/fused async kernels, reference-vs-draft
  optimization).
- Track first-try profiling success rate, agent diagnosis accuracy, and
  uninstrumented GPU performance (latency in µs, TFLOPS, MFU).
- Distill recurring edge cases into deterministic rules and CPU regression tests.
