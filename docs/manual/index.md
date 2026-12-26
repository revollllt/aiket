# AIKET Reference Manual

Release 0.0.1 · Targets: NVIDIA Hopper (SM90) and Blackwell (SM120)

This manual is the technical reference for AIKET (Agentic In-Kernel Execution Toolkit). It is written chapter by chapter in a direct, academic systems style, starting with the problem context and background on existing GPU profiling tools before covering workflows, mechanisms, interfaces, and empirical evaluations.

## Chapters (Revised)

1. [Introduction](01-introduction.md) — Problem context, limitations of current practice, overview of AIKET, and document organization. (Includes Figure 1.)
2. [Background](02-background.md) — Execution model of modern GPU kernels, existing profiling approaches (Nsight Systems, Nsight Compute, NVIDIA IKET), and GPU compilation and instrumentation trade-offs. (Includes Figure 2.)

## Subsequent Chapters (Draft Reference — Pending Chapter-by-Chapter Revision)

- [Profiling and Optimization Workflow](02-profiling-and-optimization-workflow.md) — Closed-loop optimization, execution and attribution hierarchy, instrumentation granularity, and Code-as-Policy boundaries.
- [Timing, Telemetry, and Overhead Model](03-timing-telemetry-and-overhead-model.md) — Occupancy preservation, SM and global clock domains, Periodic PM Sampling co-observation, fidelity status, and uninstrumented verification.
- [Bottleneck Analysis and Diagnostics](04-bottleneck-analysis-and-diagnostics.md) — Multi-kernel breakdown and Launch Overhead, four-segment SOL attribution, asynchronous pipelines and Hidden/Exposed Latency, Warp Specialization, Load Imbalance, PC Stall taxonomy, and differential profiling.
- [Probe Sites and Plan Contract](05-probe-sites-and-plan-contract.md) — Automatic and PC-Sampling-guided placement, explicit selectors, Multi-Pass Refinement with `sites.json`, source markers, and the `sites.json` schema.
- [Buffering, Aggregation, and Registers](06-buffering-aggregation-and-registers.md) — Standard and compact slab layouts, 1019/123 auto-fit, Stop-on-Full Buffer, Ring Buffer, In-Register Aggregation, and Occupancy-preserving register allocation.
- [Binary Patching and Runtime Injection](07-binary-patching-and-runtime-injection.md) — CFG, basic block, dominator, and liveness verification; Store Sinking and packed probe schedules; CUPTI CUBIN Patching; multi-rank and framework integration.
- [Agent Interface and Schemas](08-agent-interface-and-schemas.md) — The compact Structured Summary, offline Post-Mortem Query interfaces, capture directory layout, and versioned additive schemas.
- [CLI Reference](09-cli-reference.md) — Complete reference for every AIKET subcommand and flag.
- [Environment and Troubleshooting](10-environment-and-troubleshooting.md) — Environment variables, safety refusal diagnostics, buffer sizing, and multi-GPU troubleshooting.
- [Release Notes and Benchmarks](11-release-notes-and-benchmarks.md) — Release history, verified AIKET vs NCU benchmark matrix, five-layer module governance, and known limitations.

## Quick Navigation

- Integrating a Coding Agent? Read [SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md).
- Checking module boundaries? See [ARCHITECTURE.md](../ARCHITECTURE.md).
- Looking up ISA-specific patching constraints? See [docs/isa_notes/](../isa_notes/README.md).
