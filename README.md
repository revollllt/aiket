<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/banner_light.svg">
    <img alt="AIKET" src="docs/images/banner_light.svg" width="300">
  </picture>
</p>

<p align="center">
  <a href="docs/manual/index.md"><b>Reference Manual</b></a> ·
  <a href="GETTING_STARTED.md"><b>Getting Started</b></a> ·
  <a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> ·
  <a href="docs/wiki/00-execution-model.zh.md"><b>执行模型图解</b></a> ·
  <a href="docs/wiki/README.md"><b>Handbook (EN)</b></a> ·
  <a href="docs/wiki/README.zh.md"><b>技术手册 (中文)</b></a> ·
  <a href="docs/isa_notes/README.md"><b>ISA Notes</b></a> ·
  <a href="CHANGELOG.md"><b>Changelog</b></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat"></a>
</p>

**AIKET** is an in-kernel GPU profiler for coding agents and kernel engineers.
Trace one launch to see which warps waited, what overlapped, and which thread
blocks finished last.

<p align="center">
  <a href="docs/manual/figures/fig1-profiling-hierarchy.svg">
    <img alt="AIKET selects probe sites, instruments compiled SASS, records warp events and reconstructs a GPU timeline for offline analysis." src="docs/manual/figures/fig1-profiling-hierarchy.svg" width="100%">
  </a>
</p>
<p align="center">
  <a href="#quickstart">Capture a kernel</a> ·
  <a href="docs/manual/01-introduction.md">How it works</a> ·
  <a href="#production-traces">Measured traces</a>
</p>

## Highlights

- **Inspect one launch offline.** Start with `show --agent` for findings and fidelity checks. Query stalls, phases, late CTAs and SASS windows, compare two captures, or open the timeline in HTML or [Perfetto](https://ui.perfetto.dev).
- **Trace compiled kernels.** CUPTI injection supports CUDA C++, CUTLASS, Triton, CuTe DSL, prebuilt cubins and supported CUDA Graph launches without editing the launcher or kernel source.
- **Choose the observation.** Use an uninstrumented Activity overview to rank kernels or a PC Sampling prepass to guide placement. Periodic PM Sampling can run alongside the warp probes. [See how many times each mode runs the workload.](docs/manual/10-cli-reference.md)
- **Control probe cost.** The splicer checks register liveness, pending accesses and occupancy limits. For long loops, `reg-sum` and `reg-last` keep measurements in registers until exit.
- **Record C++ values.** The optional `--backend source` recorder recompiles a temporary source file to evaluate 32-bit payload expressions.
- **Analyze with Python's standard library.** The core has no third-party Python dependencies.

<details>
<summary>Low-level binary splicing guarantees and ISA safety details</summary>

- **Zero-extra-GPR hazard model:** Filters scratch GPRs against liveness, pending scoreboard holds, in-flight asynchronous `WGMMA`/`HGMMA` operands, and hardware-reserved tail registers (`guaranteed_cap - 2`, matching static and `USETMAXREG` quotas).
- **Full-predicate borrowing & local windowing:** Automatically preserves a live predicate via `SEL`/`ISETP.NE.AND` when all seven predicates are live, and supports observation-preserving `±3`-instruction local shifting at saturated PCs.
- **Long-loop & DVFS support:** Zero-extra-GPR circular ring buffers (`--overflow-mode ring`) and 2-slot mid-kernel `(globaltimer64, sm_clock32)` `SYNC` anchors (`AIKET_SYNC_ANCHOR` / `--sync`).
- **Control-flow & ELF relocation:** Handles `PC 0x0` branch targets, convergence `BREAK`, `EIATTR_KPARAM_INFO_V2` large parameter structs, `EIATTR_INSTR_REG_MAP` (`0x40`), internal `CALL.REL.NOINC`/`RET.REL.NODEC` sub-function calls with `.symtab` relocation, `BRX` `.nv.constant2` jump tables (`EIATTR 0x34`), and conditional early `EXIT` redirection.
- **Fail-closed safety:** Explicitly refuses unmodeled indirect forms (`BRXU`/`JMX`, non-table `BRX`), external `.rela.text` device calls, and unreviewed ambiguous dual-build matches (`needs_review`).

</details>

---

## Quickstart

### Installation

Requires Linux with a supported NVIDIA GPU (see [Hardware Support](#hardware--tracing-modes)), Python `>= 3.10`, a C++17 compiler (`g++` or `clang++`), CUDA driver (`libcuda.so.1`), and CUDA Toolkit (`nvdisasm`, `cuobjdump`, CUPTI headers + `libcupti.so`).

```bash
git clone https://github.com/revollllt/aiket.git
cd aiket
python3 -m pip install -e .
aiket --version
```

### Test and profile the same kernel

Declare events in [MLA decode](examples/mla_decode/mla_decode.cu) and use
the same [wrapper](examples/mla_decode/wrapper.py) for both runs.
The only change is `use_profiler=True` in Python or `--use-profiler` on the CLI.

```bash
# Use sm_120a on Blackwell
nvcc -std=c++17 -arch=sm_90a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin
python3 examples/mla_decode/run.py mla_decode.cubin
python3 examples/mla_decode/run.py mla_decode.cubin --use-profiler
```

Open `mla_trace_out/trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev).
The [walkthrough](examples/mla_decode/README.md) covers event declarations,
buffer reset and export. [FlashAttention-3](examples/flashattention3/README.md)
and [Llama 1B](examples/llama1b/README.md) use the same flag with external launchers.
All three examples record paired intervals by default.

| Example | Declared events | Perfetto file |
| --- | --- | --- |
| [MLA decode](examples/mla_decode/mla_decode.cu) | Per-KV scores, softmax weights and weighted V reduction, then output normalization | `mla_trace_out/trace.pftrace` |
| [FA3 forward](examples/flashattention3/events.cuh) | Overlapping QK and PV through their respective waits, rescale and softmax packing | `fa3_trace_out/trace.pftrace` |
| [Llama 3.2 1B](examples/llama1b/events.cuh) | RMS input preparation, matvec and store tiles, QKV store completion and logits buffer release | `llama1b_trace_out/trace.pftrace` |

The external examples use matching `-lineinfo` builds. See the [example guide](examples/README.md)
for supported source revisions, compiled copies and alternate placements.

### Trace an Unmodified Kernel

```bash
# Offline preview on CPU (no GPU required)
aiket trace --cubin U.cubin --dry-run -o preview_out

# Use discoverable AIKET markers or select SASS ranges and waits automatically
aiket trace --kernel my_kernel_name -o trace_out -- python3 run_workload.py

# CTA lifetimes only (0 interior probes, 32 B/warp slab)
aiket trace --kernel my_kernel_name --auto cta -o lifetimes -- python3 run_workload.py
```

Without markers, the default plans up to 16 sites. The nominal 1,024 slots
per warp [fit 1,019 ordinary records](docs/manual/07-buffering-aggregation-and-registers.md) in an 8 KiB stop buffer.
It can omit resource-conflicting intervals before launch, down to lifetimes only.
Inspect the actual sites and omissions in `patched.json`. Explicit `--auto`
forces skeleton discovery and reports scratch allocation failures.
See [automatic tracing](GETTING_STARTED.md#automatic-tracing).

### Inspect, Compare, and Export

```bash
aiket show trace_out                              # Fidelity banner, phase latencies, and CTA/SM balance
aiket show trace_out --agent                      # JSON findings and measurement limitations
aiket show trace_out --brief                      # JSON coverage, last exits, same-count peers and limitations
aiket show trace_out --pipeline                   # Measured SM-cycle ASCII pipeline (median active CTA)
aiket show trace_out --pipeline --cta tail        # Latest active CTA to exit
aiket compare baseline_out candidate_out --json   # Side-by-side capture or summary diff
aiket ui                                         # Drop capture directories into a local timeline
aiket ui sparse fine --combine --task-key tile   # Follow the same work across two profiling runs
aiket report trace_out -o trace_out/report.html   # GPU → SM → CTA → warp → instruction
aiket export trace_out -o trace.pftrace           # Stream binary Perfetto trace (or .pftrace.gz)
aiket merge rank0 rank1 -o merged.pftrace         # Multi-GPU / multi-rank binary merge
```

Start the [local viewer](GETTING_STARTED.md#local-timeline-viewer) once and
drop in one or more captures. Choose **Reconstruct passes** for different
probe layouts of the same workload. In the viewer or the
[offline report](GETTING_STARTED.md#interactive-report), start with the
**Findings** rows, which list what is unusual in this launch. Press **N** to
open the next one. Expand any SM to compare CTA lifetimes and warp tasks. Click
an interval to inspect its SM clock reads, writebacks, original SASS and confirmed dependencies.
Use [multiple passes](GETTING_STARTED.md#warp-tasks-across-profiling-passes)
to resolve additional task boundaries or follow a work ID across CTAs.
Captures made with `--pm` also show device counters on the launch timeline.
Use **Export figure** for a paper or slide figure as SVG or PNG.
Add [paired kernel timings](GETTING_STARTED.md#measurement-perturbation)
to measure the impact of instrumentation on latency and candidate ranking.

```python
import aiket

# Selective single-CTA decode with full-GPU SM clock calibration
trace = aiket.load_trace("trace_out", cta=(0, 0, 0), include_events=False)
```

<details>
<summary>More examples: JIT <code>--range</code> tracing and built-in <code>examples/mla_decode/</code> walkthrough</summary>

#### Trace a JIT kernel (Triton / CuTe DSL / TileLang / PyTorch) by `-lineinfo`

```bash
aiket trace \
  --kernel my_kernel_name \
  --range qk_gemm=kernel.py:25-33 \
  --range softmax=kernel.py:37-45 \
  --capacity 128 \
  -o trace_out \
  -- python3 run_workload.py
```

Use `--dry-run` with `--cubin U.cubin` for offline previews. For `--range` and CUDA markers, the preview identifies setup hoisted ahead of an earlier line's barrier and skips it along proven straight-line paths; use an explicit occurrence such as `kernel.py:25@1-33` to pin a region.

#### Trace the built-in CUDA C++ example (`examples/mla_decode/`)

```bash
# Use -arch=sm_90a on Hopper or -arch=sm_120a on Blackwell
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin

# Preview exact SASS PCs and inferred payloads on CPU
aiket trace --cubin mla_decode.cubin --source examples/mla_decode/mla_decode.cu \
  --capacity 128 --dry-run -o mla_trace_out

# Capture on GPU (writes trace.bin, launch.json, patched.json, and summary.json)
aiket trace --cubin mla_decode.cubin --source examples/mla_decode/mla_decode.cu \
  --capacity 128 -o mla_trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

Keep `trace.bin`, `launch.json`, `patched.json`, and `summary.json` together as the capture record. On SM90, use `aiket show trace_out --async` for [automatic WGMMA and TMA wait analysis](GETTING_STARTED.md#async-waits-and-slot-reuse). Capture with `--auto async` for a dedicated probe budget. Explicit `--async-plan` bindings remain available. For a reviewed `sites.json`, run `aiket splice U.cubin sites.json -o patched.cubin` (or `aiket.optimize_standalone(original, sites, output)` in Python).

</details>

---

## Comparison

AIKET complements hardware-counter profilers like NCU—it does not replace them. Always evaluate final kernel latency on unmodified binaries.

| | NCU | Source Timers / Macros | **AIKET (SASS Backend)** |
| :--- | :---: | :---: | :---: |
| **Observation granularity** | Kernel / PC-sampled counters | Per-warp events | **Per-warp SM-cycle timeline** |
| **Measurement impact** | Depends on metrics and replay mode | Recompilation can change registers and scheduling | Checks register budgets and theoretical residency. Probes can still affect timing. |
| **Source / launcher changes** | None | Kernel, build, and launcher edits | **None** (CUPTI cubin swap) |
| **JIT & closed cubins** | Supported | Requires framework source edits | **Supported** (`--auto` / `--range`) |
| **Best used for** | Roofline, occupancy, L2/HBM, bank conflicts | Arbitrary C++ payload expressions | **Warp roles, async overlap, tail skew, waits** |

---

## Production Traces

### FlashAttention-3 on H100

[![Measured FlashAttention-3 warp timeline on H100](docs/images/trace_fa3_fwd_h100.png)](docs/images/trace_fa3_fwd_h100.png)

This BF16 forward pass (`B=1, S=4096, H=64, D=128`) recorded **809,984 ranges**
with no unmatched endpoints. Both images used 168 GPRs per thread. The median
instrumented span was 409.2 µs versus 393.5 µs without probes
([+4.0% in this experiment](docs/wiki/22-reading-production-traces.md)).

### FlashMLA on H100

| H100 FlashMLA Dense (`B=32, H=128, KV=8192`, `+3.5%` span, `240 → 240` GPR) | H100 FlashMLA Sparse FP8 (`B=16, S=32768, top-k=2048`, `+2.6%` span, `168 → 168` GPR) |
| :---: | :---: |
| [![H100 FlashMLA Dense timeline](docs/images/trace_flashmla_dense_h100.png)](docs/images/trace_flashmla_dense_h100.png) | [![H100 FlashMLA Sparse FP8 timeline](docs/images/trace_flashmla_sparse_h100.png)](docs/images/trace_flashmla_sparse_h100.png) |

See [Getting Started](GETTING_STARTED.md#measured-production-kernel-showcases) and [Chapter 22: Reading Production Traces](docs/wiki/22-reading-production-traces.md) for full breakdowns including **255-GPR Triton (Kimi KDA)** and **MLA Decode**.

---

## Hardware & Tracing Modes

### Supported GPU Architectures

| Architecture | Compute Capability | Verified GPUs | Notes |
| :--- | :---: | :--- | :--- |
| **Hopper** | `SM 90` (`sm_90a` / `sm_90`) | H100, H200, H20 | Includes per-role register checks for `USETMAXREG` |
| **Blackwell** | `SM 120` (`sm_120a` / `sm_120`) | RTX PRO 6000D, RTX 50 series | Standalone (`UR0–UR79` payloads, `regs=255` static decode) |

### Tracing Modes

| Mode | Source Edits | Extra Build | Best For |
| :--- | :---: | :---: | :--- |
| **0. Automatic (`--auto` / `--auto cta`)** | None | None | First look at SASS work, waits, and CTA lifetimes—even without `-lineinfo` |
| **1. Source line ranges (`--range` / `--mark`)** | None | None | **Triton**, **CuTe DSL (Python)**, **TileLang**, prebuilt cubins with `-lineinfo` |
| **2. Zero-intrusion macros (`aiket_markers.cuh`)** | Light no-op macros | None (`U.cubin` only) | **CUDA C++** and **CUTLASS / CuTe C++** (auto-infers loop payloads) |
| **3. Numbered sentinels (`--marked M.cubin`)** | Explicit marker IDs | One companion cubin | Deterministic offline matching to PCs and payloads in `U` |
| **4. Explicit sites (`--sites sites.json`)** | None | None | Reviewed PC and register bindings (`aiket splice` / `aiket.optimize_standalone`) |

---

## Documentation

| Resource | Description |
| :--- | :--- |
| **[Reference Manual](docs/manual/index.md)** | Illustrated guide to capture modes, measurement limits, offline queries, CLI examples and benchmarks |
| **[Getting Started](GETTING_STARTED.md)** | CLI reference, source recorder, capture format, and MLA decode walkthrough |
| **[Architecture](docs/ARCHITECTURE.md)** & **[Roadmap](docs/ROADMAP.md)** | 5-layer module boundaries, contracts, and milestones |
| **[AIKET glossary](docs/wiki/99-glossary.md)** · **[中文术语表](docs/wiki/99-glossary.zh.md)** | Preferred terms, measurement definitions and limits of interpretation for `summary.json` |
| **[Technical Handbook (EN)](docs/wiki/README.md)** | 23-chapter deep dive with runnable CPU labs: ELF/`-lineinfo`, SASS CFG/liveness/OPEX/WGMMA, 128-bit encoding, CUPTI injection, `.pftrace`, and Agent loops |
| **[中文技术手册](docs/wiki/README.zh.md)** | 23 章完整中文版原理教程（全章配纯 CPU 动手实验）、真实内核读图实战与术语速查表 |
| **[ISA Notes](docs/isa_notes/README.md)** | Silicon-verified instruction encodings, ABI offsets, and hardware hazards |
| **[Agent Skill](.agents/skills/optimize-kernel/SKILL.md)** | Code-as-Policy workflow for Coding Agents (see [AGENTS.md](AGENTS.md)) |

---

## License

AIKET is released under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
