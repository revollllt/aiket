# 01 Why In-Kernel Fine-Grained Tracing Matters

> Language: **English** | [中文](01-intro.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Even if you have never read SASS assembly before, build a complete mental model of GPU execution and in-kernel observation in 10 minutes—why `nsys` and `ncu` leave blind spots, why source-level instrumentation slows down and distorts kernels, and why AIKET splices probes directly into clean machine code.
> **Source**: [README.md](../../README.md), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)

---

## 1.1 Understanding GPU Kernel Execution Through a Restaurant Kitchen

In modern LLM inference and training, an Attention kernel such as FlashAttention-3 or FlashMLA finishes in only a few hundred microseconds on an NVIDIA H100. For developers used to CPU programming, the clearest way to picture what happens inside those few hundred microseconds is to imagine a GPU as a mega-restaurant with **132 independent kitchens (SMs, Streaming Multiprocessors)**:

```text
One NVIDIA H100 GPU (132 SMs)
┌───────────────────────────┐  ┌───────────────────────────┐
│ SM 0                      │  │ SM 1                      │  ... × 132
│  ┌─────────────────────┐  │  │  ┌─────────────────────┐  │
│  │ CTA (Thread Block)  │  │  │  │ CTA (Thread Block)  │  │
│  │  WG0 (W0..W3) Prep  │  │  │  │  WG0 (W0..W3) Prep  │  │
│  │  WG1 (W4..W7) Wok A │  │  │  │  WG1 (W4..W7) Wok A │  │
│  │  WG2 (W8..W11) Wok B│  │  │  │  WG2 (W8..W11) Wok B│  │
│  └─────────────────────┘  │  │  └─────────────────────┘  │
└───────────────────────────┘  └───────────────────────────┘
```

Drop the three most common GPU terms into this analogy and they click immediately:

- **CTA (Cooperative Thread Array / Thread Block)**: One full order assigned to a single kitchen. All cooks on that order share the kitchen's prep counter (Shared Memory, SMEM) and synchronize via bells (barriers).
- **Warp (32 threads)**: The **smallest crew that moves in lockstep**. The hardware scheduler does not issue instructions thread by thread; it fetches and issues them for a group of 32 threads (one warp) together.
- **Warpgroup (WG, 4 consecutive warps = 128 threads)**: A team unit introduced on Hopper (SM90). Modern high-performance kernels rely heavily on **Warp Specialization**: in FlashAttention-3, `WG0` (`W0–W3`) uses the TMA engine exclusively to haul K/V ingredients from the warehouse (HBM) onto the counter (SMEM), while `WG1` (`W4–W7`) and `WG2` (`W8–W11`) take turns on the high-heat wok (Tensor Cores) for matrix multiplies (`QK`, `PV`) and run `softmax` on the side burners.

When you lay out a GPU kernel's lifetime on a timeline, **bottlenecks are almost never a single slow arithmetic instruction—they are coordination imbalances across teams**: the producer team falls behind so consumers sit idle waiting for barriers, or `softmax` `exp2` fails to stagger cleanly against Tensor Core `WGMMA`.

---

## 1.2 Why `nsys` and `ncu` Cannot See Inside a Kernel

Most GPU engineers already keep two official NVIDIA tools on hand, but each has a blind spot when inspecting what happens *inside* one kernel launch:

| Tool | Observation Scope | What It Answers | What It Still Misses |
| :--- | :--- | :--- | :--- |
| **Nsight Systems (`nsys`)** | Macro host + GPU timeline | Which kernel took `393.8 µs`, launch gaps, stream overlap | A kernel is a **solid opaque block** on the timeline; you cannot zoom in to see what `W0` vs. `W4` was doing at `180 µs` |
| **Nsight Compute (`ncu`)** | Aggregated hardware counters for one kernel | Tensor Core utilization, HBM bandwidth, register count, average stall reasons | Gives a **whole-kernel average soup**; cannot reconstruct temporal order such as "KV block 0 paid a `140 ns` cold miss while blocks 1–7 were steady" or how `WG1` and `WG2` interleaved |

In kitchen terms: `nsys` tells you "the table took 10 minutes from order to serving"; `ncu` tells you "the kitchen spent an average of 35% of those 10 minutes waiting on ingredients"; to actually eliminate that 35% wait, you need a **second-by-second Gantt chart per team and per step**. That is the exact problem **In-Kernel Event Tracing** solves.

---

## 1.3 Why Inserting Timing Macros Directly in CUDA Source Distorts Measurements

The most natural first instinct is: why not drop a few `clock()` / `globaltimer()` reads into the CUDA source—or insert `iket-cuda` macros (`IKET_RANGE_PUSH` / `IKET_RANGE_POP`) built for the official IKET profiler—and recompile with `nvcc`?

On a CPU that is often harmless. On a **register-saturated, tightly scheduled GPU kernel**, source-level instrumentation immediately triggers the **Observer Effect**:

1. **Compiler scheduling gets broken**: To stop the compiler from hoisting or sinking timing points, source macros must use `asm volatile` barriers. Once `ptxas` hits that wall, it can no longer interleave memory loads and math across the boundary to hide latency.
2. **Register pressure climbs or spills**: Holding timestamps, event IDs, and buffer pointers consumes extra General-Purpose Registers (GPRs), easily pushing a kernel past its hardware tier (such as `168` or `240` registers on H100) and forcing slow Local Memory spills that change the kernel's execution shape.
3. **Global-timer quantization steps**: Reading `SR_GLOBALTIMERLO` at every event suffers a **`32 ns` hardware step** on Hopper (SM90). For a micro-phase like `softmax_exp` lasting ~`190 ns`, timestamps snap crudely to `192 ns` or `224 ns`, introducing visible step quantization error.

On the **same NVIDIA H100 80GB HBM3 (132 SMs, CUDA 13.1, same Slurm job)**, we ran a strictly controlled comparison on production **FlashAttention-3 Forward** (`B=1, S=4096, H=64, D=128`, Causal BF16, all 12 warps = `1,584` active warps) using the **exact same 5 source phases and `809,984` dynamic ranges** (`tma_kv_load` `31,744`, `qk_pv_wgmma` `253,952`, `softmax_online` `253,952`, `pv_wait_rescale` `253,952`, `final_rescale` `16,384`; Stock `U` is the mean of sandwiched 30-iteration post-warmup CUPTI medians `393.36 / 393.56 µs`, differing by `0.20 µs` / `0.05%`; AIKET and Official IKET are 5-run warmed-up medians of the identical on-GPU `SR_GLOBALTIMER` kernel span):

| Approach | Build & Workflow | GPR / Spill | Dynamic Ranges | Timestamp Resolution | H100 Kernel Time | vs. Stock `U` |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: |
| **Stock `U`** (CUPTI median) | Unmodified `U.cubin` | `168` / `0 B` | — | — | `393.5 µs` | `0.0%` |
| **AIKET** (standalone) | Zero source edits, single `U.cubin` | `168 → 168 (+0)` / `0 B` | `809,984` | `~0.60 ns` (1 SM cycle) | **`409.2 µs`** | **`+4.0%`** |
| **Official IKET** (`run-iket`) | Same 5 macros `M.cubin` + two-pass `run-iket` | `168` / `0 B` | `809,984` | `32 ns` (`globaltimer` steps) | **`432.0 µs`** | **`+9.8%`** (`2.4×` AIKET excess) |

Plotting each capture's median representative CTA (AIKET `SM29 CTA #59` and Official IKET `SM86 CTA #66`, both with 16 dynamic causal Q-tiles and identical 5-phase colors) on the same `0..462 µs` axis—and zooming into a 4.8 µs steady-state window—directly exposes the compiler observer effect: Official IKET's source macro barrier before `warpgroup_wait<0>()` places all `66` `MUFU.EX2` ops inside `softmax_online` (sum of phase medians `768 + 160 = 928 ns`), whereas AIKET preserves untouched `U.cubin`'s `13 + 53` cross-barrier placement (sum of phase medians `309 + 488 = 797 ns`, `131 ns` lower):

![AIKET vs. Official IKET on H100 FlashAttention-3](../images/aiket_vs_iket_fa3_h100.png)

---

## 1.4 AIKET's Core Idea: Perform "Micro-Surgery" After Compilation

Since exposing timing macros to the compiler causes the distortion, AIKET flips the order: **let `nvcc` or Triton compile the cleanest, fastest native binary `U.cubin` untouched, then splice tiny probes directly into SASS machine code via binary splicing**.

The entire end-to-end flow has five stages:

```text
  Source / Lines / Macros     Native Compiler (nvcc / Triton)
  kernel.cu + -lineinfo ─────────────────────────────────► Clean U.cubin (0 compiler intrusion)
                                                               │
               ┌───────────────────────────────────────────────┘
               ▼
  [1] Frontend Site Resolution (elf.py / lineinfo.py / lines.py)
      Resolve source lines or zero-intrusion macros to exact SASS PCs & payload registers
               ▼
  [2] Static Analysis (operands.py / flow.py / hazards.py / roles.py)
      Analyze CFG, liveness, scoreboard/WGMMA hazards, and warp-role register quotas
      to find physically free scratch registers with +0 GPR increase
               ▼
  [3] Binary Splicing (standalone.py / isa/emit.py)
      Splice compact SM-clock probes into U.cubin and relocate branches/jump tables → patched.cubin
               ▼
  [4] Runtime Injection (runtime/aiket_inject.cpp)
      Intercept cuLaunchKernel via CUPTI, swap U for patched.cubin, append trace_buf pointer
               ▼
  [5] Calibration & Compact Outputs (calibration.py / decode.py / pftrace.py)
      Keep lossless trace.bin + tiny summary.json; fast load_trace() or streaming .pftrace on demand
```

Think of instrumenting an already-tuned Formula 1 car for telemetry:
- **Source instrumentation** redesigns the chassis and welds heavy sensors into the engine block—changing weight, balance, and aerodynamics.
- **AIKET** keeps every factory bolt untouched, measures unused pockets inside each bay, mounts featherweight wireless sensors without changing chassis dimensions, and reconciles the telemetry logs after the lap.

---

## 1.5 Code-as-Policy: Where Coding Agents Fit In

The **AI** in AIKET does *not* mean having an LLM hand-write placeholder SASS per kernel—generating ad-hoc machine code per kernel is slow and brittle, and one missed branch offset or scoreboard hazard crashes on silicon.

Instead, AIKET follows a strict **Code-as-Policy** split (see [AGENTS.md](../../AGENTS.md) and [Chapter 23](23-agent-optimization-loop.md)):
- **Agents handle semantic discovery and edge cases**: reading source and disassembly to resolve observation boundaries, interpreting bottlenecks from `summary.json`, and proposing kernel optimizations.
- **Deterministic code executes validated general rules**: liveness analysis, hazard checking, instruction encoding, branch relocation, and clock calibration all live in reusable `aiket/` modules guarded by pure-CPU unit tests.
- **Explicit refusal when unsafe**: whenever AIKET encounters unmodeled indirect branches (such as `BRXU`/`JMX`) or external device calls, it fails fast rather than silently emitting a corrupt binary.

---

## Summary & Next Chapter

We established three core intuitions: GPU kernel bottlenecks live in per-warp timeline coordination; source-level instrumentation perturbs compiler scheduling and suffers `32 ns` timer quantization; AIKET compiles clean `U.cubin` first and splices zero-extra-GPR SM-clock probes afterward, cutting runtime overhead by more than 3×.

In [Chapter 02: Environment Setup & Your First Trace](02-setup-and-first-trace.md), you will build and run the zero-dependency `examples/mla_decode/` fixture and walk through every output file in `mla_trace_out/`.
