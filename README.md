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

**AIKET** (Agentic In-Kernel Execution Toolkit) is a toolkit for GPU kernel optimization agents, built on zero-intrusion in-kernel event tracing. It captures sub-nanosecond, per-warp execution timelines inside production NVIDIA GPU kernels—with **zero extra GPRs (`+0` GPR)** and **zero compiler intrusion**. Instead of inserting blocking timing macros before `nvcc`, AIKET lets your compiler generate an untouched production binary (`U.cubin`) and splices compact SM-cycle probes directly into SASS machine code after compilation.

Works across **CUDA C++**, **CUTLASS / CuTe C++**, **Triton**, **CuTe DSL (Python)**, **TileLang**, and prebuilt cubins—with zero third-party Python dependencies.

### Three Pillars

| Pillar | What it does | Status |
| :--- | :--- | :--- |
| **Trace profiler** | Zero-intrusion SM-cycle tracing with its own collector, record format, decoder and Perfetto output | In this repository: `aiket trace` |
| **Hardware model** | Static per-instruction work model and replay of the observed launch; CUPTI PM and Range profiling calibrate and validate it at microsecond resolution | In this repository: `aiket show --hw`, `aiket export --hw-view`; nanosecond counter reconstruction in progress |
| **SASS rewriting + Lean verification** | Controlled SASS transformations checked by a small Lean kernel before they run on the GPU | In development, not yet in this repository |

---

## Why AIKET?

- **Zero compiler perturbation (`+0` GPR, `0 B` spill):** Compiles your production binary untouched, then splices probes into physically free slots verified against live ranges, scoreboards, async WGMMA hazards, and Hopper `USETMAXREG` quotas.
- **Single-SM-cycle resolution (`~0.57 ns` on H100):** Records local `SR_CLOCKLO` cycles per event and linearly calibrates against GPU-wide `SR_GLOBALTIMER` entry/exit/sync anchors—avoiding the `32 ns` global-timer quantization step.
- **Zero launcher edits:** A zero-trampoline CUPTI injector (`libaiket_inject.so`) transparently intercepts `cuLaunchKernel`, swaps in the spliced cubin, and appends the trace-buffer argument—including for JIT frameworks and CUDA Graphs.
- **Compact, agent-friendly outputs:** Stores lossless `trace.bin` + a `~3 KB` `summary.json`, loads any single CTA in ~10 ms via `aiket.load_trace(cta=...)`, and streams native binary `.pftrace` / `.pftrace.gz` timelines for [Perfetto UI](https://ui.perfetto.dev).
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

### AIKET vs. Official IKET on H100 FlashAttention-3 Forward

Strictly controlled comparison on the **same NVIDIA H100 80GB HBM3** (`132` SMs, CUDA 13.1, same Slurm job) running Dao-AILab's production causal **FlashAttention-3 forward** kernel (`B=1, S=4096, H=64, D=128`, BF16 — Llama-3 70B / Qwen-72B prefill, all `12` warps/CTA = `1,584` active warps) with the **exact same 5 phases and `809,984` dynamic ranges** (`tma_kv_load` `31,744`, `qk_pv_wgmma` `253,952`, `softmax_online` `253,952`, `pv_wait_rescale` `253,952`, `final_rescale` `16,384`; `0` unmatched, `out/lse max_abs_diff = 0.0` vs. Stock `U`):

| Mode | Workflow | GPR / Spills | Ranges | Resolution | H100 Duration | vs. Stock `U` |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: |
| **Stock `U`** (CUPTI) | Unmodified `U.cubin` | `168` / `0 B` | — | — | `393.5 µs` | `0.0%` |
| **AIKET** (standalone) | Zero source edits, single `U.cubin` | `168 → 168 (+0)` / `0 B` | `809,984` | `~0.60 ns` (1 SM cycle) | **`409.2 µs`** | **`+4.0%`** |
| **Official IKET** (`run-iket`) | Same 5 macros `M.cubin` + 2-pass `run-iket` | `168` / `0 B` | `809,984` | `32 ns` (`globaltimer`) | **`432.0 µs`** | **`+9.8%`** (`2.4×` AIKET excess) |

> *Controlled protocol:* Stock `U` (`393.5 µs`) is the mean of sandwiched 30-iteration post-warmup CUPTI medians (`393.36 µs` before / `393.56 µs` after, differing by `0.20 µs` / `0.05%`); AIKET (`409.2 µs`, `[409.15..409.92]`) and Official IKET (`432.0 µs`, `[431.10..432.96]`) are 5-run warmed-up medians of the identical on-GPU `SR_GLOBALTIMER` kernel span (`max(exit_ts) - min(entry_ts)` across all 132 SMs) over the exact same `809,984` ranges. Disassembly shows Official IKET's source macro barrier before `warpgroup_wait<0>()` places all `66` `MUFU.EX2` ops into `softmax_online` (sum of phase medians `768 + 160 = 928 ns`), whereas AIKET preserves untouched `U.cubin`'s `13 + 53` cross-barrier placement (sum of phase medians `309 + 488 = 797 ns`, `131 ns` lower).

![AIKET vs Official IKET on H100 FlashAttention-3 forward](docs/images/aiket_vs_iket_fa3_h100.png)

### More Live All-Warp Production Traces

| H100 FlashMLA Dense (`B=32, H=128, KV=8192`, `+3.5%` span, `240 → 240` GPR) | H100 FlashMLA Sparse FP8 (`B=16, S=32768, top-k=2048`, `+2.6%` span, `168 → 168` GPR) |
| :---: | :---: |
| [![H100 FlashMLA Dense timeline](docs/images/trace_flashmla_dense_h100.png)](docs/images/trace_flashmla_dense_h100.png) | [![H100 FlashMLA Sparse FP8 timeline](docs/images/trace_flashmla_sparse_h100.png)](docs/images/trace_flashmla_sparse_h100.png) |

See [Getting Started](GETTING_STARTED.md#measured-production-kernel-showcases) and [Chapter 22: Reading Production Traces](docs/wiki/22-reading-production-traces.md) for full breakdowns including **SM120 255-GPR Triton (Kimi KDA)** and **MLA Decode**.

---

## Hardware & Frontend Support

### GPU Architectures

| Architecture | Compute Capability | Verified GPUs | Notes |
| :--- | :---: | :--- | :--- |
| **Hopper** | `SM 90` (`sm_90a` / `sm_90`) | H100, H200, H20 | Standalone + Official IKET `U + M -> A` |
| **Blackwell** | `SM 120` (`sm_120a` / `sm_120`) | RTX PRO 6000D, RTX 50 series | Standalone (`UR0–UR254` payloads, `regs=255` static decode) |

### Tracing Modes

| Mode | Source Edits | Extra Build | Best For |
| :--- | :---: | :---: | :--- |
| **1. Source line ranges (`--range` / `--mark`)** | None | None | **Triton**, **CuTe DSL (Python)**, **TileLang**, third-party / prebuilt cubins |
| **2. Zero-intrusion macros (`aiket_markers.cuh`)** | Light macros (expand to no-ops) | None (`U.cubin` only) | **CUDA C++** and **CUTLASS / CuTe C++** (auto-infers loop payloads) |
| **3. `iket-cuda` macro shim (`aiket_iket_compat.cuh`)** | Swap `#include` | Optional `M.cubin` | Existing `iket-cuda` kernels or complex C++ payload expressions |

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

**2. Zero compiler intrusion — trace the built-in CUDA C++ example (`examples/mla_decode/`):**

```bash
# Use -arch=sm_90a on Hopper or -arch=sm_120a on Blackwell
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin

# Preview exact SASS PCs and inferred payloads on CPU before running on GPU
aiket trace --cubin mla_decode.cubin --source examples/mla_decode/mla_decode.cu \
  --capacity 128 --dry-run --out-dir mla_trace_out

# Capture on GPU (writes trace.bin, launch.json, patched.json, and ~3 KB summary.json)
aiket trace --cubin mla_decode.cubin --source examples/mla_decode/mla_decode.cu \
  --capacity 128 --out-dir mla_trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

**3. Inspect summaries, export `.pftrace`, or load a single CTA in Python:**

```bash
aiket show mla_trace_out                              # Instant terminal summary from summary.json
aiket export mla_trace_out -o trace.pftrace           # Stream binary Perfetto trace (or .pftrace.gz)
aiket export mla_trace_out -o cta0.pftrace --cta 0,0,0
aiket merge rank0 rank1 -o merged.pftrace             # Direct binary multi-GPU / multi-rank merge
```

```python
import aiket

# Selective single-CTA decode (~10 ms) with full-GPU SM clock calibration
trace = aiket.load_trace("mla_trace_out", cta=(0, 0, 0), include_events=False)
```

<details>
<summary>Official IKET SDK optimization backend (<code>U + M -&gt; A</code>)</summary>

AIKET also optimizes binaries that collect through the official IKET runtime (`run-iket`), transplanting official recording sites from `M.cubin` back onto clean `U.cubin` while preserving official metadata, record formats, and decoding:

```bash
aiket U.cubin M.cubin sites.json -o A.cubin
```

See [examples/affine/README.md](examples/affine/README.md), [examples/flashmla/README.md](examples/flashmla/README.md), and [Chapter 16](docs/wiki/16-official-iket-backend.md) for full walkthroughs.

</details>

---

## Documentation

| Resource | Description |
| :--- | :--- |
| **[Getting Started](GETTING_STARTED.md)** | Day-to-day CLI quick reference, all three tracing modes, and runnable examples |
| **[Technical Handbook (English)](docs/wiki/README.md)** | 23-chapter deep dive with runnable CPU labs: ELF/`-lineinfo`, SASS CFG/liveness/OPEX/WGMMA, 128-bit encoding, CUPTI injection, `.pftrace`, and Coding Agent loops |
| **[中文技术手册](docs/wiki/README.zh.md)** | 23 章完整中文版原理教程（全章配纯 CPU 动手实验）、真实内核读图实战与术语速查表 |
| **[ISA Notes](docs/isa_notes/README.md)** | Silicon-verified SM90 & SM120 instruction encodings, ABI offsets, and hardware hazards |
| **[Agent Skill](.agents/skills/optimize-kernel/SKILL.md)** | Reusable Code-as-Policy workflow for Coding Agents (see [AGENTS.md](AGENTS.md)) |

---

## License

AIKET is released under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
