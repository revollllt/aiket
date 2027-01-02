# AIKET Architecture (v2)

[中文执行模型](wiki/00-execution-model.zh.md) · [Module boundaries](#3-five-layer-unidirectional-module-architecture) · [Glossary](wiki/99-glossary.md)

AIKET (Agentic In-Kernel Execution Toolkit) is an **Agent-native in-kernel GPU
timeline profiler** for NVIDIA Hopper (SM90) and Blackwell (SM120), built to
help Coding Agents and kernel engineers analyze and optimize GPU kernels
accurately and in fewer iterations. See the [Reference Manual](manual/index.md)
for the complete specification.

In the [interactive report](../GETTING_STARTED.md#interactive-report), select
an SM in a GPU launch, open a CTA and follow each warp in time. A warp can
wait for a task, issue a transfer and compute a result during the same launch.
AIKET records these observations without requiring a fixed role for that warp.

![AIKET instruments the binary, aligns warp events and optional hardware samples, and reports dependencies to engineers and agents](images/aiket-overview.svg)

Warp events and optional CUPTI PM samples describe the same instrumented
launch. The timeline keeps the recorded intervals, possible completion times
and device-wide samples distinct. An engineer or agent edits the kernel and
checks correctness and latency on uninstrumented binaries outside AIKET.

## From GPU execution to observations

![GPU thread block placement, four SM subpartitions and twelve measured FA3 warp timelines](images/warp-execution.png)

**Read the top two bands as a hardware model.** A grid supplies CTAs to
available SMs. Register, shared memory, thread and block limits constrain
residency. Within a Hopper SM each of four subpartitions (SMSPs) has a warp
scheduler. It chooses from its own eligible warps. An eligible warp can go
unselected. When none are eligible, that scheduler skips an issue slot.
See [Nsight Compute, Scheduler Statistics and Hardware Model](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

**Read the last band as a measurement.** The H100 FlashAttention-3 capture
has 132 CTAs of 384 threads. The figure shows all 12 warps of CTA (0, 0, 0)
on SM 124. W0's `tma_k_wait` spans cycles 14,591–16,769 relative to the
first recorded range in this CTA. W4 and W8 cross several regions during
those 2,178 cycles. This establishes overlap of recorded intervals. It cannot
establish which warp caused the wait or how much latency could be saved.
W1–W3 have lifetime records only.

**Keep the identifiers separate.** The trace uses the CTA-local warp index.
SM ID identifies placement. On SM90, `--hw-warpid` also samples the
[hardware warp ID](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-warpid)
at entry. None of these fields records a scheduler decision. Do not assign
W0–W11 to SMSPs using a modulo rule. Use calibrated time across SMs.

## From kernel design to AIKET components

![Three kernel designs, AIKET capture and analysis components, and one warp changing tasks](images/warp-model.png)

Persistence determines whether a CTA takes more work during its lifetime.
Warp specialization determines how the work is divided within the CTA.
These choices are independent. In a megakernel, a warp can read task
descriptors and dispatch work through software queues. Its own instructions
still pass through a hardware warp scheduler. See the
[CUTLASS tile scheduler examples](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html).

The diagram follows one capture through the system. The five layers below
describe module dependencies. [Automatic placement](../aiket/placement/auto_sites.py)
and [async site discovery](../aiket/placement/async_sites.py) select sites before
execution. [Decoding](../aiket/analysis/decode.py) recovers events and intervals.
[Diagnostics](../aiket/analysis/diagnostics.py) organize lifetimes and warp timelines.
[Async analysis](../aiket/analysis/async_trace.py) associates events with successful
wait returns where evidence permits. A marker called `dispatch` alone
cannot identify which warp consumed a task.

To reproduce the view on a compatible capture, request every local warp
explicitly. By default the pipeline view selects up to eight representatives
by warpgroup and range sequence. The terminal samples intervals at column
midpoints. The figure uses the original cycle endpoints.

```bash
aiket show OUT --pipeline --cta 0,0,0 --warps 0,1,2,3,4,5,6,7,8,9,10,11 --window 14000:18000 --width 92
```

---

## Following one observation

Start with the question that is hard to answer from a kernel-wide profile.
For example, which instructions ran between two recorded events on warp 4?

| Step | Where to look | Evidence to follow |
| --- | --- | --- |
| Select original instructions | [Site resolution](../aiket/placement/plan.py), [payloads](../aiket/placement/payload.py), [range audits](../aiket/placement/ranges.py) | Offline and intercepted cubins use the same plan schema. The original listing is lazy and shared within one request. A marked image has its own listing. |
| Allocate probe resources | [Splicer](../aiket/instrumentation/standalone.py), [scratch registers](../aiket/instrumentation/scratch.py) | `allocate_warp_slab` reserves the uniform registers. `place_records` selects each observation PC using liveness, register budgets and pending accesses. Only resource exhaustion can move a sample to another safe PC. |
| Schedule stores | [Writeback](../aiket/instrumentation/schedule.py), [launch resources](../aiket/instrumentation/occupancy.py) | By default each probe writes immediately. For a pair, check each clock and predicate from its own sample to the common store boundary. Keep both sample PCs fixed. The [experimental direct-launch API](PROBE_REGISTER_PLAN.md#direct-launch-api) can spend extra GPRs only for new pairs at unchanged theoretical CTA capacity. |
| Encode and relocate | [Probe words](../aiket/instrumentation/probes.py), [relocation](../aiket/instrumentation/relocation.py) | Encode each final allocation once. Encoding errors stop the splice. Compare `requested_pc` with `original_pc` in the original image and check `probe_schedule.pairs` for clock and store PCs in the patched image. |
| Capture a launch | [Host launch](../aiket/runtime/profile.py), [CUPTI injector](../aiket/runtime/aiket_inject.cpp) | The injector supplies the full launch symbol and separate paths for its cubin and report. Match the buffer with its launch metadata and `patched.json`. |
| Reconstruct events | [Capture selection](../aiket/timeline/capture.py), [warp scan](../aiket/timeline/scan.py), [calibration](../aiket/timeline/calibration.py) | Identify a visit by rank, CTA, local warp and event ordinal. Several visits can have the same site ID or time. |
| Interpret and inspect | [Measurements](../aiket/analysis/fidelity.py), [selection](../aiket/analysis/selection.py), [pipeline](../aiket/views/pipeline.py), [HTML](../aiket/views/report.py), [Perfetto](../aiket/views/pftrace.py) | Compare the same selection. Detailed JSON uses the first sorted rank. Merged summaries and Perfetto include all ranks. CTA and SM filters restrict exported events. |

With an automatic asynchronous capture, inspect the same CTA as the HTML
report without rendering it. For an explicit plan, pass its path to `Plan`.

```python
from aiket.analysis.async_trace import Plan
from aiket.analysis.decode import Capture
from aiket.analysis.tensor import analyze_execution

with Capture.from_dir("OUT").scan() as scan:
    analysis, tensor = analyze_execution(scan, Plan(scan), (0, 0, 0))
    print(analysis.health, analysis.findings)
    if tensor is not None:
        bounds, missing = tensor
        print(len(bounds), missing)
```

Each bound refers to an observed dependency. Missing evidence stays visible in
`missing`. A probe timestamp alone cannot separate queueing, service and result
visibility. Compare paired whole-kernel measurements separately from record
completeness.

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
- No multi-pass counter replay. The optional CUPTI PM sampler collects a
  single compatible metric set alongside the timeline.

---

## 2. Three-Tier Agent Interface

All SASS frontends resolve to `sites.json`. Both backends use the same
capture files (`trace.bin`, `launch.json`, `patched.json`, `summary.json`).
The `backend` field distinguishes `standalone_sm_clock` from `source_sm_clock`.

1. **Level 0 — Auto-profile.** With no site flags, `aiket trace` resolves
   readable AIKET markers first and uses `skeleton` if none exist.
   `--auto` forces skeleton discovery. It uses the SASS CFG to find up to three loops by exclusive work
   or straight-line work. Its default 16-site budget prioritizes SM90 async
   boundaries. Ordinary ranges require a single reachable basic block and
   unique fallthrough edges. TMA waits require a verified retry path to a
   successful return. `--auto async` reserves the full site budget for async
   observations. Convergence targets are excluded. With `--auto ranges`,
   L2 brackets the committing MMA and TMA issue instructions with two
   samples each. The commit binding uses the end sample. The TMA issue
   binding uses the start sample carrying the barrier address. Waits
   retain their own measured boundaries.
   `--auto cta` records only INIT and EXIT warp headers. Skeleton discovery
   warns and uses this layout when it cannot prove a safe range.
   On implicit skeleton and `--auto ranges` requests, L3 can report a specific record allocation
   conflict to L2, remove the dependent sites and recheck the remaining
   placement before execution. The proposed plan stays intact. The emitted
   report records the IDs, omissions and effective mode. L4 groups complete
   CTAs by observed per-site counts per local warp. L5 projects coverage,
   last exits and peer comparisons with `show` and `show --brief`.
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
instrumentation and L4 decoding. The presentation views (`views/`) depend only
on L4. Instrumentation and decoding share wire constants and site naming through
the dependency-free `site_format.py`. Importing `aiket.analysis.decode` loads no
site resolvers, binary analysis or splicer. The package-level `SourceTrace`
reads source declarations only when constructed.

The lazy [Profiler](../aiket/profiler.py) entry point also belongs to Layer 5.
A [kernel wrapper](../examples/mla_decode/wrapper.py) supplies the current
CUDA context, launch dimensions, stream and ctypes arguments. With
`use_profiler=True`, the direct launcher reuses L2 event resolution, L3
instrumentation, L4 buffer decoding and the Perfetto writer. The default
path loads the original image. When an external library owns the launch,
the [example adapter](../examples/extension.py) starts the existing CUPTI
injector in a child process before importing the library. Its
[excerpt reader](../examples/events.py) combines scoped event markers and
reviewed compiler occurrences into checked line ranges. The regular L2
resolver builds the site plan. L3 verifies pairing on the original control
flow and keeps these endpoints fixed.

```text
L5 API and CLI ──► L2, L3, L4 and views
L5 views ──► L4 decode and diagnostics
L4       ──► shared record format, L2 instruction analysis for WGMMA bounds
L3       ──► L2 site resolution and L1 binary operations
L2       ──► L1 binary and ISA core
```

### Layer Contracts

- **Layer 1 (`isa/` — `elf.py`, `flow.py`, `operands.py`, `hazards.py`, `roles.py`, `lineinfo.py`, `sm90.py`, `sm120.py`, `emit.py`, `wgmma.py`, `denvdis.py`, …)**:
  Deterministic SM90/SM120 SASS decoding, CFG/liveness, `USETMAXREG` role
  register budgets, scoreboard & async WGMMA hazards, 128-bit encoding, and ELF
  relocation. [Instruction](../aiket/isa/common.py) carries the original
  word and register effects. The [operand decoder](../aiket/isa/operands.py)
  uses the destination index and register widths of each qualified form.
  An unsupported static form can request native life ranges. A malformed
  life table stops analysis. The control fields and execution class feed
  [the CFG analysis](../aiket/isa/flow.py) of possible deferred CTA barriers
  and priority on entry. These annotations cannot release register holds
  or qualify an otherwise unsafe insertion. The [opcode catalog](../aiket/isa/opcodes.py)
  combines shared families with the forms in [sm90.py](../aiket/isa/sm90.py)
  and [sm120.py](../aiket/isa/sm120.py). For example, range discovery counts
  both warp and warpgroup MMA, while only the latter uses the SM90 group
  scoreboard. See the [ISA layout](isa_notes/README.md#where-instruction-forms-live).
- **Layer 2 (`placement/` — `sites.py`, `markers.py`, `lines.py`, `auto_sites.py`, `async_sites.py`, `match.py`, `payload.py`, `plan.py`, `ranges.py`, `inspect.py`)**
  Resolves automatic, marker, line and sentinel inputs into site plans.
  Includes static SASS range audits, placement previews, and read-only source/PC window inspection (`inspect.py`).
- **Layer 3 (`instrumentation/` — `standalone.py`, `source.py`, `scratch.py`, `probes.py`, `schedule.py`, `relocation.py`, `occupancy.py`; `runtime/` — `profile.py`, `aiket_inject.cpp`, `activity_overview.h`, `pc_sampler.h`, `pm_sampler.h`, …)**
  Produces runnable instrumented binaries (Load-Time Binary Patching or
  explicit `source` nvcc recording) and captures traces, multi-kernel Activity overviews (`activity_overview.h`), PC Sampling (`pc_sampler.h`), and Periodic PM Sampling (`pm_sampler.h`) via the CUPTI injector (`libaiket_inject.so`).
- **Layer 4 (`timeline/` — `trace_format.py`, `calibration.py`, `scan.py`, `capture.py`; `analysis/` — `decode.py`, `diagnostics.py`, `fidelity.py`, `pm.py`, `async_trace.py`, `tensor.py`, `selection.py`, `agent_summary.py`, `overview.py`)**
  Owns decoded records, clock calibration, launch tails, repeated visits,
  warp-peer comparison and async wait analysis. It combines optional
  `async_bindings` from `patched.json` with per-CTA evidence or uses an
  explicit plan. Each warp event belongs to one CTA and carries a warp
  index and event ordinal. A wait pairs two events on one warp. A dependency
  links observed operations to successful wait returns. TMA uses barrier
  addresses and observed generations, while WGMMA uses collective groups.
  Warp labels describe tasks and never determine a match. Fixed participant
  lists apply only to explicitly declared TMA transfers. Summary schema 2
  adds `fidelity`, `cta_work` and register counts. The pipeline uses unwrapped
  SM clocks and recorded cycle lengths. Cross-SM comparisons use launch time
  in nanoseconds. [tensor.py](../aiket/analysis/tensor.py) resolves dense BF16 work
  from [SM90 WGMMA instructions](../aiket/isa/wgmma.py) and applies
  SM capacity constraints to confirmed WGMMA groups. These conditional
  completion bounds reuse the measured event references. They cannot add
  dependency edges or identify actual arbitration order.
  [work_kind.py](../aiket/analysis/work_kind.py) names the kind of work on every
  path between two probes, [trust.py](../aiket/analysis/trust.py) grades whether
  their time belongs to that code, and [findings.py](../aiket/analysis/findings.py)
  ranks intervals against the median CTA of the launch. At report export,
  [Capture.machine_fields](../aiket/timeline/capture.py) resolves saved words through
  [lineinfo.py](../aiket/isa/lineinfo.py) and the [generated SASS tables](DENVDIS_PLAN.md).
  The HTML stores these operand layouts separately from the original SASS.
- **Layer 5 (`__main__.py`, `views/` — `show.py`, `compare.py`, `pipeline.py`, `report.py`, `report.html`, `tasks.html`, `hierarchy.html`, `pftrace.py`)**
  Coordinates commands and renders terminal, HTML and Perfetto output from
  the shared decode and diagnostic results. The offline report indexes
  placement and launch statistics up front. Each CTA block stores its events
  once. Intervals and confirmed dependencies reference the same zero-based
  warp event positions. The tree reads the visible CTA rows on demand.
  [work_mix.py](../aiket/views/work_mix.py) sums up the kinds of work of each CTA
  over time, so collapsed rows show what any kernel does.
  [VIEWER_PLAN.md](VIEWER_PLAN.md) defines the page layout and the fields that
  the views share.
  The task view compares independent runs at shared original PC and phase
  boundaries. A named payload can identify work assigned to different CTAs.
  Estimated subdivisions never replace recorded timestamps. Optional
  `probe_layout` v1 stores relocated spans, insertions and the patched SASS
  from splice validation for the clock inspector. Static register links use the original SASS table
  produced at splice time. Its optional `sass.encoding` v1 stores each
  original PC as a key in `words`, with a pair of 32-digit hex word and
  index into `forms`. Each form lists inclusive field ends from low to
  high, execution class, deferred barrier behavior and reuse or scheduling
  mark. `pending` lists possible barrier origins. `priority` records
  non-default and unknown entry priorities. `waits` lists the registers
  potentially held in each selected scoreboard slot. `group_waits` gives
  the WGMMA group limit independently of those slots.

  The optional `probe_barriers` v1 section of `patched.json` describes the
  instrumented path. Its `boundaries` keys are original instruction PCs.
  Each entry identifies the first sample and first store by site ID just
  before that instruction and the barrier PCs that can still reach the
  probe. An ordinary store blocks later probes at the same PC. A store
  can be at a different boundary from its sample. Recovering SASS from
  the original cubin cannot recover a missing placement. Potential waits
  produce a fidelity caution, independent of capture completeness and
  paired timing results.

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
