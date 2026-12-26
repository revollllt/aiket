# 2. Background

## 2.1. From a grid to one warp

A launch defines a grid of thread blocks, also called cooperative thread arrays (CTAs). Each CTA runs on one streaming multiprocessor (SM). Registers, shared memory, thread count and architectural limits constrain how many blocks can be resident together. Multiple CTAs can share one SM and successive waves of CTAs can reuse it.

A warp contains 32 threads. A scheduler selects among eligible warps in its subpartition. A warp may be eligible and still wait for a turn. A timestamp from a running warp gives no direct account of the other choices the scheduler had. Keep the CTA-local warp index distinct from an SM's hardware warp slot. The optional hardware ID is a sample at entry. It cannot reconstruct a scheduling history. See NVIDIA's [scheduler statistics and hardware model](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).

Four design choices affect how to read a trace.

- **Persistent scheduling.** A CTA can pull multiple work items from a queue. Two CTAs with different lifetimes may have processed different numbers of tiles. Compare work counts before interpreting a long lifetime as slow execution.
- **Warp specialization.** In a single CTA, some warps may issue loads, others may compute and others may reduce or store results. A warp can change tasks during a launch. A fixed role label cannot establish which buffer it used.
- **Asynchronous pipelines.** A Tensor Memory Accelerator (TMA) transfer can be in flight while another warp computes. A Hopper warpgroup can issue asynchronous matrix operations (WGMMA) and later wait for a group. The interval from issue to successful wait return can include independent work, scheduling delay and the wait itself.
- **Cross-device synchronization.** In a fused dispatch, compute and combine kernel, one rank may poll for a peer's writes. The longest wait on the receiving rank may originate elsewhere. Examine the other ranks and the uncertainty of their alignment.

## 2.2. Select the observation

![A workload timeline opens into three warp tracks. An adjacent compilation diagram locates source markers before backend compilation and AIKET probes in compiled SASS.](figures/fig2-instrumentation-stack.svg)

*Figure 2. The left side expands one illustrative attention launch. The right side shows two possible points of instrumentation. A precompiled image can enter the binary path directly.*

| Question | Tool or mode | What to read |
| --- | --- | --- |
| Did the host issue work late? | [Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) | CUDA API calls, queue time, execution spans and overlap with copies or other streams |
| Which kernel accounts for the most cumulative time? | `aiket trace --overview` | CUPTI kernel activities, counts and the union of recorded kernel intervals |
| Which resource is close to a hardware limit? | [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | Compute and memory throughput, occupancy, register spills, bank conflicts, source counters and sampled metrics |
| What happens between two annotated points in a CuTe DSL program? | [NVIDIA IKET](https://docs.nvidia.com/cutlass/4.6.0/media/docs/pythonDSL/cute_dsl_general/iket_profiling.html) | Explicit in-kernel events and ranges in Perfetto or JSON |
| Which CTA, warp and visit account for a long interval in the compiled kernel? | AIKET binary trace | Warp records, site mappings, clock anchors and the instructions between observations |

Nsight Compute can sample PM metrics over time. Some requested metric sets require multiple collection passes. When kernels must run concurrently to make progress, serialization or replay of a single rank can stall the workload. Consult the [Nsight Compute CLI guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) for the replay and coordination modes supported by the installed version. A timeout on one configuration does not generalize to every workload.

## 2.3. Where instrumentation enters

A CUDA frontend can lower source or a domain-specific representation to PTX. The backend turns PTX into machine instructions (SASS), allocates physical registers, schedules instructions and encodes dependency controls. A CUBIN contains the executable image and associated metadata.

**Before backend compilation.** With tracing enabled, a source recorder can evaluate an expression such as a logical tile index while its value and type are available. The added computation and stores participate in optimization and register allocation. The compiled image may differ even outside the selected range. NVIDIA IKET's CuTe DSL workflow takes explicit instrumentation operations. AIKET's optional CUDA source recorder has its own interface.

**After backend compilation.** AIKET's default path reads the original instructions, finds resources that are safe to borrow and inserts probes into a copy. A source line can help locate a boundary without compiling a recorder into the kernel. This also supports an image for which the source is unavailable, subject to the same static checks.

A dead register can still be subject to an outstanding asynchronous access. A store can introduce a new scoreboard wait. A branch target can move when the image grows. These are separate problems for the [binary splicer](08-binary-patching-and-runtime-injection.md). Even if it preserves the order of the original instructions and the theoretical occupancy, the extra instructions can change the timing of the observed program.

---

[Manual](index.md)  ·  [Previous](01-introduction.md)  ·  [Next](03-profiling-and-optimization-workflow.md)
