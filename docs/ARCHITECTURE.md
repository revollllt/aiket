# AIKET Architecture (v2)

AIKET (Agentic In-Kernel Execution Toolkit) is an **Agent-native, zero-intrusion,
in-kernel GPU timeline profiler** for NVIDIA Hopper (`SM90`) and Blackwell
(`SM120`).

Its purpose is singular: give Coding Agents and kernel engineers trustworthy,
per-warp SM-cycle visibility inside complex GPU kernels where coarse hardware
counters are blind—without perturbing compilation, adding registers, or
exposing low-level binary plumbing to everyday workflows.

---

## 1. Product Scope & Non-Goals

### Division of labor with NCU

| Optimization layer | Questions to answer | Primary tool |
| :--- | :--- | :--- |
| **Macro** | Roofline, occupancy, spills, L2/HBM bandwidth, coalescing, bank conflicts | **NCU / benchmark** (do not duplicate) |
| **Meso** | Which CTAs do useful work? SM load balance and tail skew? Warp roles? Does TMA/WGMMA async overlap happen? Who waits on whom? | **AIKET** |
| **Diff & Fidelity** | What changed between two kernel versions or vs. a reference (e.g., cuDNN/FA3)? Did probes distort the measurement? | **AIKET** (`aiket compare` and fidelity diagnostics, shipped in M2) |
| **Micro** | Exact SASS PC boundaries or closed-source cubin inspection | **AIKET** (`sites.json` expert mode) |

### Explicit Non-Goals

The following are intentionally outside the AIKET product repository (prior
explorations are preserved on Git tags and outside this repo):

- No microarchitecture simulator or nanosecond hardware-counter reconstruction.
- No SASS-rewriting compiler or Lean formal-verification pipeline.
- No heuristic hardware-unit FIFO pressure replay (`aiket/hw/` archived at tag `archive/hw-model-v1`).
- No legacy official IKET compatibility track (`restore.py`/`pipeline.py`/`run-iket` archived at tag `archive/official-iket-compat`).
- No bundled CUPTI PM counter extension duplicating NCU.

---

## 2. Three-Tier Agent Interface

All SASS frontends resolve to `sites.json`. Both backends use the same
capture files (`trace.bin`, `launch.json`, `patched.json`, `summary.json`).
The `backend` field distinguishes `standalone_sm_clock` from `source_sm_clock`.

1. **Level 0 — Auto-profile (shipped in M3).** `aiket trace --auto` selects
   `skeleton`. It uses the SASS CFG to find up to three loops by exclusive work
   or straight-line work, then selects up to eight ranges by default.
   Both endpoints must belong to one reachable basic block with unique
   fallthrough edges through the end probe. Convergence targets are excluded.
   `--auto cta` records only INIT and EXIT warp headers. Skeleton discovery
   warns and uses this layout when it cannot prove a safe range.
2. **Level 1 — Named markers.** `AIKET_START`, `AIKET_END` and `AIKET_POINT`
   work with both backends. The default `--backend sass` inserts probes after
   compilation. Inspect resolved PCs, snapped lines and static wait warnings
   with `--dry-run`. Line resolution skips hoisted setup only along a
   straight-line path within one loop. Default ends must follow the start.
   Explicit `@OCC` wins. Audits flag out-of-range barrier lines.
   Numbered sentinel matching via `--marked` is also available.
   The opt-in `--backend source` compiles a temporary CUDA file to evaluate
   32-bit expressions. Recompilation can change scheduling and register use.
3. **Level 2 — Expert sites and comparison.** Explicit SASS plans (`--sites`)
   and register bindings are available today. M2 ships `aiket compare` for named phases, work distribution and launch
   tails. Use `aiket show CAPTURE --pipeline` for measured single-SM intervals
   and `aiket compare BASELINE CANDIDATE` for signed changes.

---

## 3. Five-Layer Unidirectional Module Architecture

The Layer 5 CLI (`__main__.py`) orchestrates L2 site resolution, L3
instrumentation and L4 decoding. The presentation views (`show.py`,
`compare.py`, `report.py` and `pftrace.py`) depend only on L4. Instrumentation and
decoding share wire constants and site naming through the dependency-free
`site_format.py`. Importing `aiket.decode` loads no site resolvers, binary
analysis or splicer. The package-level `SourceTrace` reads source declarations
only when constructed.

```text
L5 CLI   ──► L2, L3, L4 and views
L5 views ──► L4 decode and diagnostics
L4       ──► shared record format
L3       ──► L2 site resolution and L1 binary operations
L2       ──► L1 binary and ISA core
```

### Layer Contracts

- **Layer 1 (`isa/`, `elf.py`, `flow.py`, `operands.py`, `hazards.py`, `roles.py`)**:
  Deterministic SM90/SM120 SASS decoding, CFG/liveness, `USETMAXREG` role
  register budgets, scoreboard & async WGMMA hazards, 128-bit encoding, and ELF
  relocation. Fail-closed on unsupported forms.
- **Layer 2 (`sites.py`, `lineinfo.py`, `markers.py`, `lines.py`, `auto_sites.py`, `match.py`)**
  Resolves automatic, marker, line and sentinel inputs into site plans.
  Includes static SASS range audits and placement previews.
- **Layer 3 (`standalone.py`, `source.py`, `profile.py`, `runtime/`)**:
  Produces runnable instrumented binaries (`sass` zero-intrusion splicing or
  explicit `source` nvcc recording) and captures traces via the zero-trampoline
  CUPTI injector (`libaiket_inject.so`).
- **Layer 4 (`trace_format.py`, `calibration.py`, `decode.py`, `async_trace.py`, `diagnostics.py`)**:
  Owns decoded records, clock calibration, launch tails, repeated visits,
  warp-peer comparison and explicit async wait analysis. Summary schema 2
  adds `fidelity`, `cta_work` and register counts. The pipeline uses unwrapped
  SM clocks and recorded cycle lengths. Cross-SM comparisons use launch time
  in nanoseconds.
- **Layer 5 (`__main__.py`, `show.py`, `compare.py`, `report.py`, `pftrace.py`)**
  Coordinates commands and renders terminal, HTML and Perfetto output from
  the shared decode and diagnostic results.

---

## 4. Product Contracts

- **Capture record**: `trace.bin`, `launch.json`, `patched.json`, and
  `summary.json`. Additive, versioned schema changes only; readers degrade
  explicitly when optional fields are absent.
- **`sites.json`**: Single interface between all frontends and the splicer.
- **Code-as-Policy**: Deterministic, CPU-tested code proves safety, computes
  diagnostics, and formats views; agents choose what to investigate and make
  optimization edits. Never dispatch logic by kernel name, fixed PC, input
  shape, or hardcoded register number.
