# AIKET Reference Manual

AIKET records what happened inside a GPU kernel, from the launch and placement of thread blocks to individual warp events. This reference covers the binary profiler, the optional CUDA source recorder and the tools that read a saved capture.

[First trace](../../GETTING_STARTED.md) · [Command reference](10-cli-reference.md) · [Worked examples](11-cli-examples-and-transcripts.md) · [Troubleshooting](12-environment-and-troubleshooting.md) · [Editable figures](figures/AIKET-manual.drawio)

[![AIKET follows a compiled kernel from probe placement through a recorded launch to an offline warp timeline and uninstrumented verification.](figures/fig1-profiling-hierarchy.svg)](01-introduction.md)

## Start with a question

| I want to… | Start here |
| --- | --- |
| Find the dominant kernel or a long gap between launches | [Choose a profiling mode](03-profiling-and-optimization-workflow.md) and [interpret the Activity overview](05-bottleneck-analysis-and-diagnostics.md) |
| Understand why a consumer warp waits | [Read the clocks](04-timing-telemetry-and-overhead-model.md), then [separate pre-issue and post-issue time](05-bottleneck-analysis-and-diagnostics.md) |
| Record an unmarked interval or reduce buffer loss | [Extend the site plan](06-probe-sites-and-plan-contract.md) and [choose what to retain](07-buffering-aggregation-and-registers.md) |
| Check what changed in the executable | [Trace the sample and the store](08-binary-patching-and-runtime-injection.md) |
| Automate analysis or compare captures | [Read the schemas](09-agent-interface-and-schemas.md) and [follow a real comparison](11-cli-examples-and-transcripts.md) |
| Decide whether a timing difference is meaningful | [Check fidelity](12-environment-and-troubleshooting.md) and [inspect the underlying runs](13-release-notes-and-benchmarks.md) |

## Chapters

| Chapter | Focus |
| --- | --- |
| [1. Introduction](01-introduction.md) | A first capture and the questions it can answer |
| [2. Background](02-background.md) | GPU execution, profiling scope and where probes enter compilation |
| [3. Profiling and Optimization Workflow](03-profiling-and-optimization-workflow.md) | Target selection, offline investigation and a controlled change |
| [4. Timing, Telemetry and Overhead](04-timing-telemetry-and-overhead-model.md) | SM cycles, clock anchors, PM windows and paired timing costs |
| [5. Bottleneck Analysis and Diagnostics](05-bottleneck-analysis-and-diagnostics.md) | Utilization, async waits, launch tails, coverage and interpretation |
| [6. Probe Sites and Plan Contract](06-probe-sites-and-plan-contract.md) | Placement, selectors, payloads, source markers and incremental plans |
| [7. Buffering, Aggregation and Registers](07-buffering-aggregation-and-registers.md) | Per-warp storage, overflow policies and register budgets |
| [8. Binary Patching and Runtime Injection](08-binary-patching-and-runtime-injection.md) | Control flow, writeback schedules, relocation and CUPTI substitution |
| [9. Agent Interface and Schemas](09-agent-interface-and-schemas.md) | Capture files, response fields, rank selection and missing evidence |
| [10. CLI Reference](10-cli-reference.md) | Public commands, arguments, option combinations and workload run counts |
| [11. CLI Examples and Command Transcripts](11-cli-examples-and-transcripts.md) | Offline transcripts from archived launches and reproducible CPU fixtures |
| [12. Environment and Troubleshooting](12-environment-and-troubleshooting.md) | Setup, failures, fidelity states and collector settings |
| [13. Release Notes and Benchmarks](13-release-notes-and-benchmarks.md) | Version scope, logged candidate timings and limits on inference |

For the code structure see [Architecture](../ARCHITECTURE.md). For implementation detail see the [handbook](../wiki/README.md) and [ISA notes](../isa_notes/README.md). The [kernel optimization skill](../../.agents/skills/optimize-kernel/SKILL.md) describes the agent workflow.

The numbered illustrations have one editable page per chapter in the [draw.io source](figures/AIKET-manual.drawio). The published SVGs use outlined lettering so they display consistently without the editing font, Chalkboard SE.
