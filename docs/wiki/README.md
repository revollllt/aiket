# AIKET Technical Handbook: Zero-Overhead In-Kernel GPU Tracing from First Principles (23 Chapters)

> Compatibility examples in this chapter refer to `archive/official-iket-compat`. See [Getting Started](../../GETTING_STARTED.md) for current commands.

> Language: **English** | [中文](README.zh.md) | Quick CLI Reference: [GETTING_STARTED.md](../../GETTING_STARTED.md) | Architecture ISA Notes: [docs/isa_notes/](../isa_notes/README.md)

This handbook serves two audiences: GPU engineers writing CUDA, CuTe, or Triton kernels who want to see per-warp phase latencies and pipeline bubbles without perturbing production schedules; and systems developers who want a ground-up, textbook-style tour of how zero-extra-GPR SASS binary splicing works under the hood.

Organized into **6 Parts, 23 Chapters, plus a Glossary**, every chapter builds intuition first and then walks straight into real repository source code, 128-bit SASS bitfields, and runnable CPU-only Python labs (Chapters 04–23 each include a live-verified experiment). If you want your first trace in 5 minutes, start with [GETTING_STARTED.md](../../GETTING_STARTED.md) or [Chapter 02](02-setup-and-first-trace.md); if you want to understand or extend AIKET, read straight through.

---

## Reading Paths

Start with the [execution model and component diagrams](../ARCHITECTURE.md) to connect warp scheduling with a measured 12-warp timeline.

| Your Goal | Recommended Path |
| :--- | :--- |
| **Trace your own CUDA / Triton kernel quickly** | [01](01-intro.md) → [02](02-setup-and-first-trace.md) → [03](03-tracing-modes.md) → [22](22-reading-production-traces.md) |
| **Understand how source lines, markers & dual builds map to SASS PCs** | [04](04-cubin-elf-and-params.md) → [05](05-lineinfo-and-occ-regions.md) → [06](06-macro-scan-and-loop-payloads.md) → [07](07-sentinel-and-fingerprint-match.md) |
| **Master static `+0` GPR allocation & physical safety proofs** | [08](08-reading-sass-and-operands.md) → [09](09-sass-cfg-and-convergence.md) → [10](10-liveness-and-fixed-point.md) → [11](11-opex-scoreboard-and-wgmma-hazards.md) → [12](12-usetmaxreg-roles-and-predicate-borrow.md) |
| **Learn 128-bit SASS encoding, probes & binary relocation** | [13](13-encoding-128bit-sass.md) → [14](14-standalone-probes-and-ring.md) → [15](15-binary-relocation-bra-call-brx.md) → [16](16-official-iket-backend.md) |
| **Study CUPTI injection, CUDA Graphs / CuTe, clock calibration & `.pftrace`** | [17](17-cupti-injection-and-cache.md) → [18](18-jit-cuda-graph-and-cute.md) → [19](19-sm-clock-calibration-and-wrap.md) → [20](20-compact-binary-pftrace-and-merge.md) |
| **Port to a new GPU architecture (e.g., SM100) or build Agent loops** | [21](21-sm90-vs-sm120-and-extending.md) → [22](22-reading-production-traces.md) → [23](23-agent-optimization-loop.md) → [docs/isa_notes/](../isa_notes/README.md) |

---

## Table of Contents & Source Map

### Part 1: Getting Started & Mental Model (Chapters 01–03)

| Chapter | Highlights | Source / Assets |
| :--- | :--- | :--- |
| [01 Why In-Kernel Tracing Matters](01-intro.md) | SM/CTA/Warp fundamentals, `nsys`/`ncu` blind spots, why source macros distort `-O3` schedules, and H100 FA3 benchmarks | [README.md](../../README.md), [aiket_vs_iket_fa3_h100.png](../images/aiket_vs_iket_fa3_h100.png) |
| [02 Setup & Your First Trace](02-setup-and-first-trace.md) | Installing AIKET, running `examples/mla_decode`, reading the 4 default artifacts, and using `show` / `export` / `load_trace` | [examples/mla_decode/](../../examples/mla_decode/README.md), [aiket/__main__.py](../../aiket/__main__.py) |
| [03 Choosing Among Tracing Modes](03-tracing-modes.md) | Comparing Option 1 (`-lineinfo`), Option 2 (`aiket_markers.cuh`), and Option 3 (`iket-cuda` compat) across CUDA/CUTLASS/Triton/CuTe | [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh), [aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh) |

### Part 2: Frontend — From `.cubin` & Source to Exact SASS PCs (Chapters 04–07)

| Chapter | Highlights | Source |
| :--- | :--- | :--- |
| [04 Cubin ELF Anatomy, EIATTR Attributes & Parameter Appending](04-cubin-elf-and-params.md) | 64-bit CUDA ELF layout, ABI v7/v8 `e_flags`, `.nv.info` & 4 `EIATTR` classes, and `append_u64_parameter()` | [aiket/isa/elf.py](../../aiket/isa/elf.py) |
| [05 `-lineinfo` Parsing, `@OCC` Regions & Static Anchor Previews](05-lineinfo-and-occ-regions.md) | `nvdisasm --print-line-info-inline`, unrolled `@1/@2` occurrences, `reordered`/`loop_mismatch` warnings & static-anchor tradeoffs | [aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py), [aiket/placement/lines.py](../../aiket/placement/lines.py) |
| [06 Zero-Compilation-Intrusion Macro Scanning & Loop Payload Inference](06-macro-scan-and-loop-payloads.md) | Compile-time-invisible `aiket_markers.cuh` macros, backedge induction-variable recovery & early-increment `payload_addend = -1` | [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh), [aiket/placement/lines.py](../../aiket/placement/lines.py) |
| [07 Dual-Build `U <-> M` Sentinel Matching & Opcode Fingerprints](07-sentinel-and-fingerprint-match.md) | `aiket_iket_compat.cuh` `PMTRIG` sentinels, surrounding opcode-window fingerprints, greedy bipartite matching & `needs_review` | [aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh), [aiket/match.py](../../aiket/placement/match.py) |

### Part 3: SASS Static Analysis & Physical Safety Proofs (Chapters 08–12)

| Chapter | Highlights | Source |
| :--- | :--- | :--- |
| [08 Reading SASS & Wide Operands: Exact Read/Write Extraction](08-reading-sass-and-operands.md) | Wide loads/stores/descriptors, `HGMMA`/`QGMMA` whitelists, fail-closed static decode & `nvdisasm --print-life-ranges` fallback | [aiket/isa/operands.py](../../aiket/isa/operands.py), [aiket/isa/sm90.py](../../aiket/isa/sm90.py) |
| [09 Control-Flow Graphs & `BSSY` / `BSYNC` / `BREAK` Convergence Stacks](09-sass-cfg-and-convergence.md) | Direct branches, `BRX` (`EIATTR 0x34`), bounded `CALL.REL`/`RET.REL` matching & reachable `BSSY`/`BSYNC` convergence edges | [aiket/isa/flow.py](../../aiket/isa/flow.py), [aiket/isa/common.py](../../aiket/isa/common.py) |
| [10 Register Liveness & Backward Fixed-Point Iteration](10-liveness-and-fixed-point.md) | Conservative predicated `def`, backedge fixed-point convergence, virtual payload reads & `PC 0x0` loop-backedge handling | [aiket/isa/flow.py](../../aiket/isa/flow.py), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) |
| [11 Why Logically Dead != Physically Free: OPEX, Scoreboards & WGMMA Hazards](11-opex-scoreboard-and-wgmma-hazards.md) | 20-bit OPEX layout, `SB0..SB5` holds, WGMMA `open`/`committed`, `tensor_fence_uses` & unbarriered async loads/pre-EXIT stores | [aiket/isa/hazards.py](../../aiket/isa/hazards.py), [aiket/isa/flow.py](../../aiket/isa/flow.py), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) |
| [12 Hopper `USETMAXREG` Quotas, Reserved Tail GPRs & Predicate Borrowing](12-usetmaxreg-roles-and-predicate-borrow.md) | Path-sensitive `register_budgets()`, `guaranteed_cap - 2`, scoreboard reclaim, 7/7 predicate `SEL`/`ISETP` borrow & ±3 window shift | [aiket/isa/roles.py](../../aiket/isa/roles.py), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) |

### Part 4: Binary Splicing, Relocation & Official Backend (Chapters 13–16)

| Chapter | Highlights | Source |
| :--- | :--- | :--- |
| [13 Hand-Encoding 128-Bit SM90 / SM120 SASS: Inside `emit.py`](13-encoding-128bit-sass.md) | Three-part 128-bit instruction layout, probe encoders & `ArchSpec` SM90 vs SM120 encoding/timing deltas | [aiket/isa/emit.py](../../aiket/isa/emit.py), [aiket/isa/arch.py](../../aiket/isa/arch.py) |
| [14 Standalone Zero-Atomic Probes: `INIT`, `RECORD`, `SYNC`, Cold `EXIT` & Ring Buffers](14-standalone-probes-and-ring.md) | Per-warp slab layout, persistent UR pairs, `INIT`/`RECORD`/`SYNC`/deduped cold `EXIT`, linear `stop` rules & branchless 3-insn `ring` | [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py), [aiket/timeline/trace_format.py](../../aiket/timeline/trace_format.py) |
| [15 Binary Relocation: `pc_map` / `branch_entry_map`, `BRA` / `BSSY`, `CALL.REL` & `BRX`](15-binary-relocation-bra-call-brx.md) | Dual PC maps, `BRA`/`BSSY`/`CALL.REL`+`MOV`+`RET.REL`/`BRX`+`.nv.constant2` relocations & ELF metadata finalization | [aiket/isa/common.py](../../aiket/isa/common.py), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py), [aiket/isa/elf.py](../../aiket/isa/elf.py) |
| [16 Official IKET Compatibility Backend (`restore_original_compute`)](16-official-iket-backend.md) | Restoring `U` compute into `M`'s shell (`U + M -> A`), `UR`/`R` placeholder addresses, age-13 `ELECT`, retirement frontiers & metadata check | [aiket/restore.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py), [aiket/native.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/native.py), [aiket/pipeline.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/pipeline.py) |

### Part 5: Runtime Injection, Calibration & Visualization (Chapters 17–20)

| Chapter | Highlights | Source |
| :--- | :--- | :--- |
| [17 Zero-Code-Change CUPTI Injection, Argument Rewriting & Auto-Splice Cache](17-cupti-injection-and-cache.md) | `CUDA_INJECTION64_PATH`, `EAGER` capture & FNV-1a cache, `kernelParams`/`extra` rewriting & multi-rank flushing | [aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp), [aiket/runtime/profile.py](../../aiket/runtime/profile.py) |
| [18 Modern AI Stacks: Triton / DeepGEMM JIT, CUDA Graphs & CuTe DSL](18-jit-cuda-graph-and-cute.md) | JIT substring lock, Standalone Graph hooks vs `include/aiket/graph.hpp` replacement, and `aiket/cute.py` host-only MLIR rebind | [aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp), [graph.hpp](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/include/aiket/graph.hpp), [aiket/cute.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/cute.py) |
| [19 Multi-SM Clock Calibration & 26-/32-Bit Counter Unwrapping](19-sm-clock-calibration-and-wrap.md) | `u32_delta`/`s32_delta` & 26-bit unwrapping, piecewise-linear `AnchorCalibrator`, DVFS tracking & multi-GPU `align_trace_clocks()` | [aiket/timeline/calibration.py](../../aiket/timeline/calibration.py), [aiket/analysis/decode.py](../../aiket/analysis/decode.py) |
| [20 Compact Binary Storage, Zero-Dependency `.pftrace` & Multi-GPU Merge](20-compact-binary-pftrace-and-merge.md) | Two-pass `StandaloneScan` & `ring` unrolling, 18-line stdlib Perfetto protobuf writer, LIFO lane splitting & `show`/`export`/`merge` | [aiket/analysis/decode.py](../../aiket/analysis/decode.py), [aiket/views/pftrace.py](../../aiket/views/pftrace.py), [aiket/views/show.py](../../aiket/views/show.py) |

### Part 6: Architectures, Production Traces & Agent Loops (Chapters 21–23)

| Chapter | Highlights | Source / Assets |
| :--- | :--- | :--- |
| [21 SM90 (Hopper) vs. SM120 (Blackwell) & Extending to New Architectures](21-sm90-vs-sm120-and-extending.md) | Six verified deltas, three `nvdisasm`-invisible silicon hazards (`LDCU`/`STG`/dead `LDC`) & 6-step porting checklist | [aiket/isa/arch.py](../../aiket/isa/arch.py), [docs/isa_notes/](../isa_notes/README.md) |
| [22 Reading Production Traces: FA3, FlashMLA & KDA Case Studies](22-reading-production-traces.md) | 4-step visual workflow on H100 FA3, FlashMLA Dense/Sparse FP8 & SM120 KDA Triton, troubleshooting & coverage diagnostics | [docs/images/](../images/), [aiket/analysis/decode.py](../../aiket/analysis/decode.py) |
| [23 Code-as-Policy: Automated Kernel Optimization & Rule Distillation with Coding Agents](23-agent-optimization-loop.md) | Low-token interfaces, `U + M -> A` / `F(M)` vs `F(A)` validation discipline & five engineering guardrails | [AGENTS.md](../../AGENTS.md), [SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md) |

### Appendix

| Chapter | Highlights |
| :--- | :--- |
| [99 AIKET glossary](99-glossary.md) · [中文](99-glossary.zh.md) | English and Chinese terminology for GPU execution, instrumentation, timing, and the interpretation of AIKET summary fields |

---

## Relationship to Other Repository Docs

- **[README.md](../../README.md)**: 30-second overview, benchmark visuals, and quick install.
- **[GETTING_STARTED.md](../../GETTING_STARTED.md)**: Day-to-day CLI cookbook and runnable end-to-end recipes.
- **[docs/isa_notes/](../isa_notes/README.md)**: Maintainer-grade SM90 / SM120 silicon encoding, hazard, and tooling evidence.
- **`docs/wiki/` (this handbook)**: Systematic 23-chapter deep-dive tutorial and source walkthrough.
