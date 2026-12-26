# 2. Background

This chapter summarizes the execution model of modern GPU kernels, reviews representative profiling tools (Nsight Systems, Nsight Compute, and NVIDIA IKET), and outlines the GPU compilation stack and instrumentation trade-offs.

## 2.1. Execution Model of Modern GPU Kernels

A CUDA kernel executes as a grid of cooperative thread arrays (CTAs) scheduled onto streaming multiprocessors (SMs). Hardware residency—how many CTAs can execute concurrently on one SM—is bounded by per-CTA register allocation, shared memory usage, thread count, and block count limits. Within an SM, warps of 32 threads are assigned to four subpartitions (SMSPs), each driven by a warp scheduler that selects an eligible warp to issue instructions every cycle.

Recent high-performance kernels on Hopper (SM90) and Blackwell (SM120) extend this baseline model with four techniques that change where performance bottlenecks appear:

- **Persistent scheduling.** Instead of launching one short CTA per output tile, a fixed grid occupies the SMs for the duration of the launch and pulls tiles or tasks from software queues in a loop. Overall latency becomes sensitive to load imbalance and straggler CTAs that drain late.
- **Warp Specialization.** Different warpgroups within the same CTA take distinct roles—for example, producer warps issuing memory loads, consumer warps issuing matrix operations, and epilogue warps writing outputs or performing reductions. Total throughput depends on keeping these roles balanced across iterations.
- **Asynchronous pipelines and barriers.** Operations such as the Tensor Memory Accelerator (TMA) and warpgroup matrix multiply-accumulate (WGMMA / HGMMA) return immediately after issue while hardware units execute them in the background. Software pipelines use multi-stage shared-memory buffers synchronized by mbarrier phase checks or dependency barriers (DEPBAR) to overlap data movement and compute. Because issue and completion are decoupled, waiting time reflects both hardware service latency and whether other work overlapped it.
- **Cross-GPU communication inside kernels.** Multi-GPU kernels (such as fused MoE dispatch-compute-combine kernels) issue NVLink reads, writes, or barrier arrivals directly from GPU threads. Synchronizing ranks in device code means delays on one GPU propagate to peers, and kernel execution must remain symmetric across devices.

Under these patterns, a kernel with moderate aggregate compute or memory utilization can still leave performance on the table because of short pipeline stalls, imbalanced producer and consumer roles, serialized epilogues, or transient synchronization waits.

## 2.2. Existing GPU Profiling Approaches

GPU profiling tools generally fall into three categories, each trading granularity against perturbation and automation.

### Nsight Systems (nsys)

Nsight Systems is a system-wide timeline profiler built primarily on the CUPTI Activity API and OS tracing. It records CPU threads, CUDA runtime and driver calls, memory copies, synchronization primitives, and GPU kernel launch intervals on a common host-device timeline.

- **Strengths.** Low collection overhead without modifying or recompiling kernels; clear visibility into multi-kernel duration breakdown, CPU-GPU launch latency, inter-kernel idle gaps, and stream or communication overlap across multiple GPUs.
- **Boundaries.** Each GPU kernel invocation appears as an opaque span with start time, end time, launch configuration, and resource metadata. Nsight Systems does not show internal stages, per-warp timing, or asynchronous waits inside a kernel.

### Nsight Compute (ncu)

Nsight Compute is a kernel-level microarchitectural profiler. It collects hardware performance counters (including Speed-of-Light compute and memory utilization, Occupancy, Register Spill bytes, cache hit rates, and shared-memory bank conflicts) as well as PC Sampling stall histograms (`SourceCounters`). Because a single hardware pass can monitor only a limited set of counter groups, Nsight Compute replays the target kernel multiple times, resetting or saving state between passes.

- **Strengths.** Authoritative macro-level diagnosis of arithmetic and memory limits, theoretical vs achieved Occupancy, register and shared-memory usage, and instruction-level stall reason histograms mapped back to SASS and source lines.
- **Boundaries.** Counters are aggregated across the entire kernel duration and all CTAs/warps, so Nsight Compute cannot show *when* a utilization dip occurred, *which* warp role waited on another, or which CTA caused a tail. PC Sampling captures stall frequencies but flattens time. In addition, multi-pass kernel replay modifies inter-device timing and can deadlock synchronized multi-GPU persistent kernels that wait on peer ranks over NVLink.

### NVIDIA IKET (Intra-Kernel Execution Tracer)

NVIDIA IKET is an intra-kernel software tracing approach designed to visualize per-warp execution timelines inside complex kernels (for example, FlashAttention kernels authored in CuTeDSL). Users mark regions of interest in source or DSL code, and the tracer inserts placeholder sequences that are compiled with the kernel and populated to record per-warp SM clock timestamps into a trace buffer exported to Perfetto.

- **Strengths.** Produces direct per-warp stage timelines showing phase durations, overlap between producer and consumer warpgroups, and repeated loop iterations at SM-cycle resolution.
- **Boundaries.** Because markers or placeholders are introduced before backend compilation, they participate in compiler optimization and register allocation. Even when end-to-end runtime overhead is modest, probes can prevent cross-region instruction scheduling (such as interleaving unrolled loops or advancing buffer releases), alter register pressure, and shift observed phase boundaries relative to the uninstrumented kernel. Placement also relies on manual annotation in source or DSL code and cannot be applied to precompiled closed-source binaries.

### Summary Comparison

| Property | Nsight Systems (nsys) | Nsight Compute (ncu) | NVIDIA IKET | AIKET |
| :--- | :--- | :--- | :--- | :--- |
| Primary granularity | Workload / kernel spans | Whole-kernel aggregates & PC stall histogram | Per-warp intra-kernel timeline | Overview + per-warp timeline + PM/PC sampling |
| Multi-pass kernel replay | No | Yes (for full metric sets) | No | No |
| Compile-time interference | None | None | Present (markers/placeholders enter compilation) | None in default SASS mode (optional source mode) |
| Closed-source CUBIN support | Yes (opaque spans) | Yes | No | Yes (when binary passes safety checks) |
| Multi-GPU persistent kernels | Yes | Replay can alter timing or deadlock NVLink sync | Requires manual integration | Yes (single pass, per-rank captures, warmup skip) |
| Structured agent interface | Exported SQLite/text | CSV / text reports | Perfetto trace | Under-4 KB JSON summary + offline Post-Mortem Queries |

These tools are complementary rather than mutually exclusive. In practice, engineers and coding agents use nsys or `aiket trace --overview` to isolate dominant kernels and inter-kernel gaps, ncu to establish macro roofline and memory-system bounds, and intra-kernel tracing (AIKET) to inspect timing, overlap, dips, and tail imbalance inside a specific kernel.

## 2.3. GPU Compilation Stack and Instrumentation Trade-offs

Modern GPU programming frontends—CUDA C++, Triton, and CuTe DSL—lower kernel source through language-specific intermediate representations (IR) into PTX virtual assembly. The backend assembler, ptxas, then performs instruction selection, physical register allocation, instruction scheduling, and control-bit generation (stall counts, yield hints, and scoreboard wait masks), emitting executable SASS packaged inside a CUBIN binary.

Instrumentation tools can enter this pipeline at four distinct points, as illustrated in Figure 2:

![GPU compilation stack and instrumentation entry points](figures/fig2-instrumentation-stack.svg)

*Figure 2. Comparison of four instrumentation entry points along the GPU compilation stack. Approaches (a) and (b) enter ptxas and participate in register allocation and scheduling; approaches (c) and (d) modify only the compiled CUBIN/SASS after ptxas completes.*

- **(a) Source or IR probes** (manual macros, Proton, Neutrino). Probes are easy to write at high-level loop boundaries and can express arbitrary payload expressions. Because they run before ptxas, the compiler allocates registers and schedules instructions around them, potentially yielding a binary whose instruction sequence and timing differ substantially from the uninstrumented kernel.
- **(b) Placeholder insertion with runtime patching** (NVIDIA IKET). Reserving slots before compilation avoids inserting full recording logic in source, but placeholders still cross ptxas, reserving registers and acting as scheduling barriers across region boundaries.
- **(c) Non-inlined binary call-out hooks** (NVBit-style frameworks). Injecting calls to an external instrumentation function after compilation avoids compile-time interference and supports closed-source binaries. However, saving and restoring register context on every probe invocation incurs high per-event runtime overhead, making fine-grained performance timing impractical inside tight loops.
- **(d) Inlined post-compile binary splicing** (AIKET default). Inserting a minimal sequence of SASS instructions directly into the compiled CUBIN leaves the compiler's original register allocation and cross-region optimizations untouched for the rest of the kernel and works across frontends and closed-source binaries. The trade-off is static analysis complexity: the splicer must prove control-flow preservation, identify dead or unused registers without overwriting live values, and preserve hardware stall and scoreboard hazards—refusing explicitly whenever a site cannot be proven safe.

Two hardware register constraints govern how much room a binary splicer has on SM90 and SM120:

- **Register allocation granularity (Occupancy plateaus).** Hardware allocates registers in discrete per-thread granularities (and per-SM total file limits). When a kernel requests a count below the next Occupancy cliff, limited static register headroom may be added without reducing resident CTAs per SM or causing Register Spill.
- **Fixed register quotas (USETMAXREG).** Warp-specialized kernels frequently use `USETMAXREG` instructions to partition registers explicitly between producer and consumer warpgroups. Because static `REGCOUNT` cannot be raised in such kernels, instrumentation must reuse uniform registers, uniform predicates, or allocated-but-unused GPRs strictly within the active role's dominator scope.

Chapter 3 builds on this background to describe the end-to-end profiling and optimization workflow in AIKET.
