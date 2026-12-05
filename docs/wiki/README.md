# AIKET Technical Handbook: Zero-Intrusion In-Kernel GPU Tracing from Scratch

> Language: **English** | [中文](README.zh.md) | Quick CLI reference: [GETTING_STARTED.md](../../GETTING_STARTED.md) | ISA notes: [docs/isa_notes/](../isa_notes/README.md)

This handbook is written for two groups of readers: GPU engineers who write CUDA, CUTLASS/CuTe, Triton, or TileLang kernels and want to see per-warp phase latencies and pipeline bubbles clearly; and developers who are newer to low-level SASS machine code but want to understand step by step how zero-compiler-intrusion binary splicing actually works.

Following a textbook style, every chapter builds intuition with concrete everyday analogies first, then grounds each mechanism directly in this repository's real source files, SASS excerpts, and verifiable outputs—no toy abstractions. If you only want your first trace in five minutes, jump straight to [GETTING_STARTED.md](../../GETTING_STARTED.md) or [Chapter 02](02-setup-and-first-trace.md). If you want to deeply understand or extend AIKET, read through in order.

---

## Reading Paths

| Your Goal | Recommended Reading Order |
| :--- | :--- |
| **Quickly trace your own CUDA / CUTLASS / Triton / TileLang kernel** | [01](01-intro.md) → [02](02-setup-and-first-trace.md) → [03](03-tracing-modes.md) → [13](13-reading-production-traces.md) |
| **Understand how AIKET achieves `+0` GPR overhead and low perturbation** | [04](04-cubin-and-lineinfo.md) → [05](05-line-mapping-and-payloads.md) → [06](06-sass-cfg-and-liveness.md) → [07](07-hazards-roles-and-zero-gpr.md) → [08](08-standalone-splicing.md) |
| **Study runtime injection, SM clock calibration, and `.pftrace` streaming** | [10](10-cupti-injection-and-cache.md) → [11](11-clock-calibration-and-pftrace.md) |
| **Extend AIKET to a new GPU architecture (e.g., SM100)** | [06](06-sass-cfg-and-liveness.md) → [07](07-hazards-roles-and-zero-gpr.md) → [12](12-sm90-vs-sm120-and-extending.md) → [docs/isa_notes/](../isa_notes/README.md) |
| **Pair AIKET with Coding Agents for an automated optimization loop** | [11](11-clock-calibration-and-pftrace.md) → [13](13-reading-production-traces.md) → [14](14-agent-optimization-loop.md) |

---

## Table of Contents & Source Map

### Part 1: Getting Started & Mental Model

| Chapter | Core Topics | Source / Assets |
| :--- | :--- | :--- |
| [01 Why In-Kernel Fine-Grained Tracing Matters](01-intro.md) | SM/CTA/Warp intuition, blind spots of `nsys`/`ncu`, why source-level instrumentation distorts kernels, binary splicing overview, and H100 FA3 measurements | [README.md](../../README.md), [aiket_vs_iket_fa3_h100.png](../images/aiket_vs_iket_fa3_h100.png) |
| [02 Environment Setup & Your First Trace](02-setup-and-first-trace.md) | Installing AIKET, building and running the zero-dependency `mla_decode` fixture, understanding the compact output set, `aiket show` / `aiket export` / `aiket.load_trace` | [examples/mla_decode/](../../examples/mla_decode/README.md), [aiket/__main__.py](../../aiket/__main__.py) |
| [03 Choosing Among the Three Tracing Modes](03-tracing-modes.md) | Source line ranges (Option 1), zero-intrusion CUDA macros (Option 2), and `iket-cuda` macro compatibility (Option 3) with a framework selection guide | [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh), [aiket_iket_compat.cuh](../../aiket/include/aiket_iket_compat.cuh) |

### Part 2: Frontend — Mapping Source Lines to Exact SASS PCs

| Chapter | Core Topics | Source |
| :--- | :--- | :--- |
| [04 Cubin ELF Layout & `-lineinfo` Parsing](04-cubin-and-lineinfo.md) | `.text.<kernel>`, `EIATTR`, constant banks, parameter tables, and why compiler unrolling creates multiple `@OCC` regions | [aiket/elf.py](../../aiket/elf.py), [aiket/lineinfo.py](../../aiket/lineinfo.py) |
| [05 Line Mapping, Loop-Variable Inference & Sentinel Matching](05-line-mapping-and-payloads.md) | Automatic loop induction register inference (`UR4` / `UR4 - 1`), dual-build `U <-> M` sentinel matching, and the `needs_review` safety gate | [aiket/lines.py](../../aiket/lines.py), [aiket/match.py](../../aiket/match.py) |

### Part 3: Static Analysis & Zero-GPR Binary Splicing Core

| Chapter | Core Topics | Source |
| :--- | :--- | :--- |
| [06 SASS Instruction Semantics, CFG & Liveness](06-sass-cfg-and-liveness.md) | Instruction read/write effects, CFG construction, `BSSY`/`BSYNC`/`BREAK` convergence, `BRX` jump tables, and register liveness | [aiket/operands.py](../../aiket/operands.py), [aiket/flow.py](../../aiket/flow.py) |
| [07 Hardware Hazards, Warp Roles & Zero-Extra-GPR Allocation](07-hazards-roles-and-zero-gpr.md) | Why logically dead does not mean physically available, scoreboard and async WGMMA holds, Hopper `USETMAXREG` quotas, and predicate borrowing | [aiket/hazards.py](../../aiket/hazards.py), [aiket/roles.py](../../aiket/roles.py) |
| [08 Standalone SM-Clock Probe Splicing & Relocation](08-standalone-splicing.md) | `INIT` / `EVENT` / `SYNC` / `EXIT` probe assembly anatomy, zero-extra-GPR `ring` mode, and branch/callee relocation | [aiket/standalone.py](../../aiket/standalone.py), [aiket/isa/emit.py](../../aiket/isa/emit.py), [aiket/trace_format.py](../../aiket/trace_format.py) |
| [09 Official IKET Optimization Backend (`U + M -> A`)](09-official-iket-backend.md) | Transplanting official `M.cubin` record points back onto clean `U.cubin`, refusal boundaries, and an `examples/affine/` walkthrough | [aiket/restore.py](../../aiket/restore.py), [aiket/native.py](../../aiket/native.py), [aiket/pipeline.py](../../aiket/pipeline.py) |

### Part 4: Runtime Injection, Clock Calibration & Visualization

| Chapter | Core Topics | Source |
| :--- | :--- | :--- |
| [10 Zero-Trampoline CUPTI Injection & Caching](10-cupti-injection-and-cache.md) | Transparent launch interception without launcher edits, parameter appending, SHA-256 cache validation, CUDA Graph, and CuTe host JIT binding | [aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp), [aiket/profile.py](../../aiket/profile.py), [aiket/cute.py](../../aiket/cute.py), [graph.hpp](../../include/aiket/graph.hpp) |
| [11 Cross-SM Clock Calibration, Compact Binary & Perfetto `.pftrace`](11-clock-calibration-and-pftrace.md) | `SR_CLOCKLO` vs `SR_GLOBALTIMER` (`32 ns` quantization), 26-bit wrap unwrapping, streaming `summary.json`, `aiket.load_trace`, zero-dependency `.pftrace`, and multi-rank `aiket merge` | [aiket/calibration.py](../../aiket/calibration.py), [aiket/decode.py](../../aiket/decode.py), [aiket/pftrace.py](../../aiket/pftrace.py), [aiket/show.py](../../aiket/show.py) |

### Part 5: Cross-Architecture, Production Traces & Agent Loop

| Chapter | Core Topics | Source / Assets |
| :--- | :--- | :--- |
| [12 Hopper (SM90) vs. Blackwell (SM120) & Extending AIKET](12-sm90-vs-sm120-and-extending.md) | `ArchSpec` abstraction, `ULDC` vs `LDCU`, constant bank shifts, `UR63–UR254`, `STG` stall, `regs=255` limits, and a checklist for new architectures | [aiket/isa/arch.py](../../aiket/isa/arch.py), [docs/isa_notes/](../isa_notes/README.md) |
| [13 Reading Production Traces: FA3, FlashMLA & KDA](13-reading-production-traces.md) | Six live H100 and SM120 traces dissected: warp-role staggering, producer starvation, HBM tail latency, and common diagnostic checks | [docs/images/](../images/) |
| [14 Automated Kernel Optimization Loops with Coding Agents](14-agent-optimization-loop.md) | Code-as-Policy division of labor, low-token feedback (`summary.json` + `load_trace`), the `optimize-iket` skill, and an end-to-end closed loop | [SKILL.md](../../.agents/skills/optimize-iket/SKILL.md), [AGENTS.md](../../AGENTS.md) |

### Appendix

| Chapter | Core Topics |
| :--- | :--- |
| [99 GPU Low-Level & AIKET Glossary](99-glossary.md) | Plain-language intuition and precise definitions for SM, CTA, Warp, Warpgroup, SASS, GPR, UR, Predicate, Scoreboard, WGMMA, TMA, `USETMAXREG`, `CS2R`, `EIATTR`, `.pftrace`, and more |

---

## How Repository Docs Divide Responsibilities

- **[README.md](../../README.md)**: 30-second overview, flagship H100 comparison figures, and installation entry point.
- **[GETTING_STARTED.md](../../GETTING_STARTED.md)**: Day-to-day CLI quick reference and runnable end-to-end recipes.
- **[docs/isa_notes/](../isa_notes/README.md)**: Maintainer-grade SM90/SM120 hardware encodings, microarchitectural hazards, and toolchain verification notes.
- **`docs/wiki/` (this handbook)**: Systematic, human-readable conceptual guide and source-code walkthrough.
