<h1 align="center">AIKET</h1>
<h3 align="center">Zero-Intrusion In-Kernel Event Tracing</h3>

<p align="center">
  | <a href="GETTING_STARTED.md"><b>Getting Started</b></a>
  | <a href="docs/wiki/README.md"><b>Handbook (EN)</b></a>
  | <a href="docs/wiki/README.zh.md"><b>技术手册 (中文)</b></a>
  | <a href="docs/isa_notes/README.md"><b>ISA Notes</b></a>
  | <a href="CHANGELOG.md"><b>Changelog</b></a> |
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
</p>

**AIKET** is an in-kernel GPU timeline profiler for coding agents and kernel
engineers on NVIDIA SM90 and SM120. It records each warp's local SM cycles
and aligns them with GPU-wide timer samples. The SASS backend splices probes
into a compiled cubin with zero additional GPRs by default.
The optional source backend recompiles a temporary CUDA file to record
arbitrary 32-bit expressions.

Use `aiket show` to find late CTAs, slow phase visits and clock coverage.
Use `aiket report` to inspect a warp and its peers. For producer and consumer
waits, supply an [async plan](GETTING_STARTED.md#async-waits-and-slot-reuse)
to `show`, `report` or `export`. Use NCU for occupancy, bandwidth and other
device counters. Measure final performance on uninstrumented builds.

The Python core uses only the standard library. SASS tracing works with CUDA
C++, CUTLASS, Triton, CuTe DSL and prebuilt cubins.

---

## Why AIKET?

- **Post-compilation insertion (`+0` GPR by default):** Splices probes into physically free slots verified against live ranges, scoreboards, async WGMMA hazards, and Hopper `USETMAXREG` quotas.
- **Single-SM-cycle resolution (`~0.57 ns` on H100):** Records local `SR_CLOCKLO` cycles per event and linearly calibrates against GPU-wide `SR_GLOBALTIMER` entry/exit/sync anchors—avoiding the `32 ns` global-timer quantization step.
- **Zero launcher edits:** A zero-trampoline CUPTI injector (`libaiket_inject.so`) transparently intercepts `cuLaunchKernel`, swaps in the spliced cubin, and appends the trace-buffer argument—including for JIT frameworks and CUDA Graphs.
- **Capture files.** Keep `trace.bin`, `launch.json`, `patched.json` and `summary.json` together. Decode a single CTA with `aiket.load_trace` or stream a binary `.pftrace` to [Perfetto](https://ui.perfetto.dev).
- **Code-as-Policy architecture:** Coding Agents resolve source/SASS semantics and diagnose bottlenecks from `summary.json`, while validated static-analysis and binary-splicing rules live in deterministic, CPU-tested Python/C++ code.

<details>
<summary>Low-level binary splicing capabilities and safety guarantees</summary>

- **Zero-extra-GPR hazard model:** Filters scratch GPRs against liveness, pending scoreboard holds, in-flight asynchronous `WGMMA`/`HGMMA` operands, and hardware-reserved tail registers (`guaranteed_cap - 2`, matching static and `USETMAXREG` quotas).
- **Full-predicate borrowing & local windowing:** Automatically preserves a live predicate via `SEL`/`ISETP.NE.AND` when all seven predicates are live, and supports observation-preserving ±3-instruction local shifting at saturated PCs.
- **Long-loop & DVFS support:** Zero-extra-GPR circular ring buffers (`--overflow-mode ring`) and 2-slot mid-kernel `(globaltimer64, sm_clock32)` `SYNC` anchors (`AIKET_SYNC_ANCHOR` / `--sync`).
- **Control-flow & ELF relocation:** Handles `PC 0x0` branch targets, convergence `BREAK`, `EIATTR_KPARAM_INFO_V2` large parameter structs, `EIATTR_INSTR_REG_MAP` (`0x40`), internal `CALL.REL.NOINC`/`RET.REL.NODEC` sub-function calls with `.symtab` relocation, `BRX` `.nv.constant2` jump tables (`EIATTR 0x34`), and conditional early `EXIT` redirection.
- **Fail-closed safety:** Explicitly refuses unmodeled indirect forms (`BRXU`/`JMX`, non-table `BRX`), external `.rela.text` device calls, and unreviewed ambiguous dual-build matches (`needs_review`).

</details>

---

## Performance & Production Traces

### Historical H100 FlashAttention-3 capture

On H100 with CUDA 13.1, a causal BF16 forward pass (`B=1, S=4096, H=64, D=128`)
recorded 809,984 ranges with zero unmatched events and 168 GPRs before and
after splicing. The five-run median instrumented span was 409.2 µs. The
unmodified kernel measured 393.5 µs using the mean of two bracketing CUPTI
medians. The 4.0% difference is specific to that workload and measurement
protocol. Probes can affect timing even when register counts stay fixed.

![FlashAttention-3 warp timeline](docs/images/trace_fa3_fwd_h100.png)

### Other recorded warp timelines

| H100 FlashMLA Dense (`B=32, H=128, KV=8192`, `+3.5%` span, `240 → 240` GPR) | H100 FlashMLA Sparse FP8 (`B=16, S=32768, top-k=2048`, `+2.6%` span, `168 → 168` GPR) |
| :---: | :---: |
| [![H100 FlashMLA Dense timeline](docs/images/trace_flashmla_dense_h100.png)](docs/images/trace_flashmla_dense_h100.png) | [![H100 FlashMLA Sparse FP8 timeline](docs/images/trace_flashmla_sparse_h100.png)](docs/images/trace_flashmla_sparse_h100.png) |

See [Getting Started](GETTING_STARTED.md#measured-production-kernel-showcases) and [Chapter 22: Reading Production Traces](docs/wiki/22-reading-production-traces.md) for full breakdowns including **SM120 255-GPR Triton (Kimi KDA)** and **MLA Decode**.

---

## Hardware & Frontend Support

### GPU Architectures

| Architecture | Compute Capability | Verified GPUs | Notes |
| :--- | :---: | :--- | :--- |
| **Hopper** | `SM 90` (`sm_90a` / `sm_90`) | H100, H200, H20 | Includes per-role register checks for `USETMAXREG` |
| **Blackwell** | `SM 120` (`sm_120a` / `sm_120`) | RTX PRO 6000D, RTX 50 series | Standalone (`UR0–UR254` payloads, `regs=255` static decode) |

### Tracing Modes

| Mode | Source Edits | Extra Build | Best For |
| :--- | :---: | :---: | :--- |
| **0. Automatic (`--auto` / `--auto cta`)** | None | None | First look at SASS work, waits and CTA lifetimes, even without line information |
| **1. Source line ranges (`--range` / `--mark`)** | None | None | **Triton**, **CuTe DSL (Python)**, **TileLang**, third-party / prebuilt cubins |
| **2. Zero-intrusion macros (`aiket_markers.cuh`)** | Light macros (expand to no-ops) | None (`U.cubin` only) | **CUDA C++** and **CUTLASS / CuTe C++** (auto-infers loop payloads) |
| **Numbered sentinels (`--marked M.cubin`)** | Explicit marker IDs | One companion cubin | Offline matching to PCs and payloads in U |
| **Explicit sites (`--sites sites.json`)** | None | None | Reviewed PC and register bindings |

Use `AIKET_START("gemm", tile)` and `AIKET_END("gemm")` with either backend.
The default SASS path preserves the compiled schedule. The [nvcc source
recorder](GETTING_STARTED.md#nvcc-source-recorder) evaluates CUDA expressions
in a temporary build with `aiket trace --backend source`. Both use the
original launcher. Recompilation may change scheduling and numerical rounding.

---

## Getting Started

### Prerequisites

- **OS & GPU:** Linux with NVIDIA **SM90** (Hopper) or **SM120** (Blackwell)
- **Toolchain:** Python `>= 3.10`, C++17 compiler (`g++` or `clang++`), CUDA driver (`libcuda.so.1`), and CUDA Toolkit (`nvdisasm`, `cuobjdump`, CUPTI headers + `libcupti.so`)

### Installation

```bash
git clone https://github.com/revollllt/aiket.git
cd aiket
python3 -m pip install -e .
```

Verify installation:

```bash
aiket --version
aiket --help
```

### Quickstart

**0. Start with an unmodified kernel**

```bash
aiket trace --cubin U.cubin --auto --dry-run
aiket trace --kernel my_kernel_name --auto --out-dir trace_out -- python3 run_workload.py
aiket trace --kernel my_kernel_name --auto cta --out-dir lifetimes -- python3 run_workload.py
```

`--auto` defaults to `skeleton`, with up to eight pairs of probes around
work and waits. Set `--max-auto-ranges N` to adjust the budget. Use
`--auto cta` for entry and exit timestamps alone. See the
[automatic tracing guide](GETTING_STARTED.md#automatic-tracing) for how to
read a lifetime-only capture.

**1. Zero source edits — trace a JIT kernel (Triton / CuTe DSL / TileLang / PyTorch) by `-lineinfo`:**

```bash
aiket trace \
  --kernel my_kernel_name \
  --range qk_gemm=kernel.py:25-33 \
  --range softmax=kernel.py:37-45 \
  --capacity 128 \
  --out-dir trace_out \
  -- python3 run_workload.py
```

Use `--dry-run` for offline previews with `--cubin`. JIT interception with
`--kernel` alone requires a live launch. For `--range` and CUDA markers,
the preview identifies setup moved ahead of an earlier line's barrier.
Default starts skip that setup only along a proven straight-line path.
Use an explicit occurrence such as `kernel.py:25@1-33` to pin a region and
inspect any barrier warnings.

**2. Zero compiler intrusion — trace the built-in CUDA C++ example (`examples/mla_decode/`):**

```bash
# Use -arch=sm_90a on Hopper or -arch=sm_120a on Blackwell
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin

# Preview exact SASS PCs and inferred payloads on CPU before running on GPU
aiket trace --cubin mla_decode.cubin --source examples/mla_decode/mla_decode.cu \
  --capacity 128 --dry-run --out-dir mla_trace_out

# Capture on GPU (writes trace.bin, launch.json, patched.json, and summary.json)
aiket trace --cubin mla_decode.cubin --source examples/mla_decode/mla_decode.cu \
  --capacity 128 --out-dir mla_trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

**3. Inspect summaries, export `.pftrace`, or load a single CTA in Python:**

```bash
aiket show mla_trace_out                              # Instant terminal summary from summary.json
aiket show mla_trace_out --pipeline                  # Median-duration active CTA
aiket show mla_trace_out --pipeline --cta tail       # Latest active CTA to exit
aiket compare mla_trace_out candidate_out --json     # Capture directories or summary files
aiket report mla_trace_out -o mla_trace_out/report.html
aiket export mla_trace_out -o trace.pftrace           # Stream binary Perfetto trace (or .pftrace.gz)
aiket export mla_trace_out -o cta0.pftrace --cta 0,0,0
aiket merge rank0 rank1 -o merged.pftrace             # Direct binary multi-GPU / multi-rank merge
```

```python
import aiket

# Selective single-CTA decode with full-GPU SM clock calibration
trace = aiket.load_trace("mla_trace_out", cta=(0, 0, 0), include_events=False)
```

Check the fidelity banner before interpreting a phase delta. The pipeline
samples measured SM-cycle ranges within one CTA. Blank cells are unmarked.
Use the HTML cycle window to inspect short ranges and their site IDs.
See [Inspecting captures](GETTING_STARTED.md#reading-a-pipeline-and-comparing-captures).

For a reviewed plan, `aiket splice U.cubin sites.json -o patched.cubin`
writes the image and `patched.json`. The Python equivalent is
`aiket.optimize_standalone(original, sites, output)` with `pathlib.Path` arguments.

---

## Documentation

| Resource | Description |
| :--- | :--- |
| **[Getting Started](GETTING_STARTED.md)** | CLI, source recorder, capture format and MLA decode walkthrough |
| **[Architecture](docs/ARCHITECTURE.md)** and **[Roadmap](docs/ROADMAP.md)** | Module boundaries and planned features |
| **[Technical Handbook (English)](docs/wiki/README.md)** | 23-chapter deep dive with runnable CPU labs: ELF/`-lineinfo`, SASS CFG/liveness/OPEX/WGMMA, 128-bit encoding, CUPTI injection, `.pftrace`, and Coding Agent loops |
| **[中文技术手册](docs/wiki/README.zh.md)** | 23 章完整中文版原理教程（全章配纯 CPU 动手实验）、真实内核读图实战与术语速查表 |
| **[ISA Notes](docs/isa_notes/README.md)** | Silicon-verified SM90 & SM120 instruction encodings, ABI offsets, and hardware hazards |
| **[Agent Skill](.agents/skills/optimize-kernel/SKILL.md)** | Reusable Code-as-Policy workflow for Coding Agents (see [AGENTS.md](AGENTS.md)) |

---

## License

AIKET is released under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
