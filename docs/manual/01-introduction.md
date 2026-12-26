# 1. Introduction

A long attention kernel can move data for one tile while multiplying matrices for another. A launch duration tells you when the last thread block finished. It leaves two questions open. Which warps waited for their inputs? Was useful work still running elsewhere during those waits?

AIKET (Agentic In-Kernel Execution Toolkit) records events inside a compiled GPU kernel. A kernel engineer or coding agent can follow a launch down to one thread block, warp and visit to an instruction. The same capture supports a compact JSON diagnosis, targeted terminal queries and an interactive timeline.

## 1.1. Why individual visits matter

Consider a warp that repeatedly waits for a buffer. The first visit may pay for filling the pipeline. Later visits may overlap most of that work with arithmetic. A single stall count at the wait instruction cannot distinguish those cases. A late wait in a fused mixture-of-experts kernel might also coincide with a delay on a peer GPU.

| Question | Evidence | Limit of the observation |
| --- | --- | --- |
| Which kernel dominates a workload? | Launch counts, durations and overlap from an Activity overview | A gap between recorded kernels has no identified cause yet. |
| Which warp waited, and when? | Repeated start and end events on a common timeline | Overlap alone cannot establish a dependency. |
| Did a change help? | Numerical checks and paired, uninstrumented timings | A trace can suggest an edit but cannot measure its production benefit. |

## 1.2. From instructions to a timeline

![An agent selects a kernel, AIKET inserts clock probes into compiled SASS, and per-warp records become a timeline. The engineer tests changes without probes.](figures/fig1-profiling-hierarchy.svg)

*Figure 1. The default binary path. The instruction sequence and warp intervals are illustrative. The lower row follows the engineer or agent from a finding to a separate performance experiment.*

1. **Choose a launch.** Give `aiket trace` a kernel name, or ask for an uninstrumented overview first. The runtime can intercept a loaded CUBIN from a CUDA C++, Triton or CuTe DSL workload. An offline CUBIN is another entry point.
2. **Place probes.** By default AIKET looks for discoverable source markers. If it finds none, it analyzes the compiled instructions. Explicit source lines, program counters (PCs) and saved plans feed the same [binary site plan](06-probe-sites-and-plan-contract.md).
3. **Instrument a copy.** The [splicer](08-binary-patching-and-runtime-injection.md) checks control flow, live registers, pending accesses and available resources before inserting instructions. The original image remains intact. The splicer can refuse a requested observation if it cannot establish safety. Inspect the effective sites and omissions in `patched.json`.
4. **Capture the launch.** The CUPTI injector substitutes the instrumented kernel. Each warp records its own timestamps. Optional periodic performance monitor (PM) samples describe device activity. PC Sampling, when requested, runs earlier on uninstrumented code.
5. **Reconstruct and inspect.** The decoder uses streaming multiprocessor (SM) clocks for local cycle counts and global timer anchors for cross-SM comparisons. The [analysis](05-bottleneck-analysis-and-diagnostics.md) identifies unusual visits and late thread blocks, and links async operations to waits where the evidence permits.

The opt-in `--backend source` path compiles a temporary CUDA source file for C++ payload expressions. That compilation can change the schedule and register allocation. Its records use the common capture format, but its probes do not pass through the SASS splicer.

## 1.3. A first investigation

On a [configured GPU host](12-environment-and-troubleshooting.md), replace `NAME` with a kernel name or distinctive substring and `./workload` with the command that launches it. Use a fresh output directory.

```bash
aiket trace --kernel NAME -o run -- ./workload
aiket show run --agent
aiket show run --tail --top 3
aiket report run -o run.html
```

Only the first command runs the workload. Check the reported kernel, launch geometry, `fidelity_status` and `issues` before interpreting a long interval. If the trace records just entry and exit, it can still answer questions about block lifetimes. It cannot tell you how much time was spent in a particular loop.

## 1.4. How to use the manual

Start with the [profiling workflow](03-profiling-and-optimization-workflow.md) to select a mode. Use [timing](04-timing-telemetry-and-overhead-model.md) and [diagnostics](05-bottleneck-analysis-and-diagnostics.md) to interpret measurements. Chapters 6–8 cover how AIKET obtains them. For automation, see [captured files and schemas](09-agent-interface-and-schemas.md), the [CLI reference](10-cli-reference.md) and [command transcripts](11-cli-examples-and-transcripts.md). [Troubleshooting](12-environment-and-troubleshooting.md) and [benchmark evidence](13-release-notes-and-benchmarks.md) cover failed observations and the limits of performance claims.

---

[Manual](index.md)  ·  [Next](02-background.md)
