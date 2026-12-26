# 1. Introduction

## 1.1. Problem Context

Recent GPU kernels for large language model training and inference increasingly combine several stages inside a single long-running launch. Operators such as FlashAttention-3, FlashAttention-4, FlashMLA, FlashKDA, Llama-style megakernels, and multi-GPU MegaMoE commonly rely on persistent CTA scheduling, Warp Specialization across producer and consumer warpgroups, asynchronous TMA data movement and WGMMA computation, and direct inter-GPU synchronization over NVLink.

At the same time, coding agents are increasingly used to iterate on kernel code written in CUDA C++, Triton, and CuTe DSL. Effective optimization—whether performed by an engineer or an agent—depends on knowing where execution time is actually spent: which stage stalls, whether latency is hidden by overlapping work, and whether specific CTAs, warps, or ranks fall behind.

## 1.2. Limitations of Current Practice

Existing profiling tools cover different parts of this problem, leaving three practical gaps during iterative optimization of complex kernels:

1. **Coarse granularity and replay constraints.** Timeline tools such as Nsight Systems (nsys) record host-device activity and kernel launch spans, treating each kernel as a black box. Hardware counter profilers such as Nsight Compute (ncu) collect detailed microarchitectural metrics and instruction-level stall histograms, but aggregate them across the entire kernel execution and rely on multi-pass kernel replay. Aggregation obscures transient utilization dips, cross-warp waits, and CTA or rank tail latency. Replay alters timing across synchronized devices and can deadlock multi-GPU persistent kernels over NVLink.
2. **Instrumentation interference and placement burden.** Software intra-kernel tracers record per-warp timestamps inside a running kernel, making internal phases visible. However, tools that insert probes or placeholders before compilation (such as source macros, IR passes, or NVIDIA IKET) participate in register allocation and instruction scheduling. This can break cross-region scheduling optimizations, increase register pressure, or require manual edits on every iteration. It also precludes tracing closed-source compiled binaries.
3. **Disconnected and verbose diagnostic outputs.** Hardware counter summaries, periodic utilization curves, warp timelines, and source mappings are typically produced by separate tools and runs in large raw formats. Without a compact, aligned view and structured offline queries, coding agents either spend large context budgets reading raw dumps or write ad-hoc parsing scripts to extract basic statistics.

## 1.3. Overview of AIKET

AIKET (Agentic In-Kernel Execution Toolkit) is a single-pass, intra-kernel GPU timeline profiler for NVIDIA Hopper (SM90) and Blackwell (SM120). Its goal is to help coding agents and kernel engineers analyze and optimize GPU kernels accurately and in fewer iterations.

Rather than optimizing for a single instrumentation metric in isolation, AIKET makes three pragmatic design choices:

- **Post-compile binary patching by default, with optional source recording.** AIKET splices SM-clock probes directly into compiled CUBIN binaries after compilation (avoiding compiler rescheduling and working on unmodified CUDA, Triton, CuTe DSL, and closed-source kernels). It reuses free uniform registers, predicates, and role-local GPRs first, uses occupancy-neutral register headroom when available on non-USETMAXREG kernels, and refuses unsafe edits explicitly rather than approximating. An opt-in CUDA C++ source backend (`--backend source`) remains available when arbitrary 32-bit payload expressions are needed.
- **Co-observed single-pass evidence.** Within one workflow, AIKET pairs zero-patching multi-kernel overviews (CUPTI Activity API, `--overview`), optional uninstrumented PC Sampling pre-passes (`--pcsamp`), optional 1 MHz Periodic PM Sampling (`--pm`), and per-warp SM-clock timelines. No multi-pass kernel replay is required.
- **Compact summaries and offline queries.** Every capture emits a Structured Summary (`show --agent`, targeting under 4 KB) containing fidelity checks, four-segment hardware utilization, top bottlenecks with source context, async wait decomposition, uncovered ratios, and PC stall hotspots. Built-in read-only Post-Mortem Queries (`show --stalls`, `--phases`, `--tail`, `--pm-window`, and `inspect --pc`/`--around`) answer follow-up questions offline from the same capture.

![Profiling hierarchy and AIKET overview](figures/fig1-profiling-hierarchy.svg)

*Figure 1. (a) Three observation layers in GPU profiling, from workload-level timelines to intra-kernel per-warp timelines. (b) AIKET's single-pass flow: unmodified CUBIN binaries and a reusable `sites.json` plan feed the binary splicer and CUPTI injector, producing capture artifacts, compact summaries, and iterative refinements.*

Final performance claims in AIKET workflows are always measured separately on uninstrumented binaries using warmed, order-swapped runs reporting latency (us), TFLOPS, and MFU.

## 1.4. Document Organization

Chapter 2 presents the GPU execution model, reviews existing profiling tools (nsys, ncu, and NVIDIA IKET), and summarizes the compilation and instrumentation trade-offs that shape AIKET. Subsequent chapters in this manual cover the profiling workflow, timing and overhead model, bottleneck diagnostics, the `sites.json` plan contract, buffering and register allocation, binary patching and runtime injection, agent interfaces and schemas, CLI reference, environment troubleshooting, and empirical benchmark results. See the [manual index](index.md) for the complete chapter list.
