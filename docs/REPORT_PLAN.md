# From a GPU launch to a warp instruction

**Implemented in `aiket report`** · [Usage](../GETTING_STARTED.md#interactive-report) ·
[Paired kernel timings](../GETTING_STARTED.md#measurement-perturbation)

An engineer should be able to find a late CTA, follow a warp to a particular
wait, inspect the original instructions, and check which events the wait
confirms. Keep the same selection available to a coding agent through
`aiket show --select`. The [execution model](ARCHITECTURE.md) describes
what the probes observe. The [glossary](wiki/99-glossary.md) defines the terms.

## One report, progressively more detail

Keep a visible path back to the launch. Selecting a row expands the next
level in place. Preserve the time window, filters and scroll position on
return. Allow direct jumps to a CTA or a tail entry.

| Selection | What the user sees | Question to answer |
| --- | --- | --- |
| GPU / launch | Capture, rank and device when known. One row per observed SM on a shared ns axis, CTA counts, coverage and last exits. | Where did this launch finish late? |
| SM | One bar per CTA, labeled by grid coordinates. Sort by entry, lifetime or exit. Show overlapping lifetimes and marker counts. | Did a CTA start late, run longer, or reach different sites? |
| CTA | Every local warp on aligned lanes. Show lifetimes, intervals and point events. Distinguish missing records from lifetimes with no interior events. | What was each warp doing during this window? |
| Warp interval or point | Highlight this occurrence and its peers. Show time, cycles, site IDs, payload when recorded, original SASS and links to related events. | What did we measure and which dependencies can we establish? |

Use calibrated launch-relative ns across SMs. Offer cycles within one SM
when its clock is unambiguous. Keep captures in separate clock domains.
Show partial coverage, overflow and ambiguous placement where they affect
the selection. SM activity uses the observed peak as its denominator.
Lifetime overlap alone cannot establish issue activity or hardware occupancy.

The same view covers ordinary kernels, persistent loops and warp-specialized
megakernels. A warp may fetch a task, dispatch it and later compute.
Use recorded sites and iteration payloads where available. Leave gaps
unclassified. Never assign a permanent role or a hardware scheduler from
the local warp index.

### First walkthrough

Use the archived H100 FA3 example from the [architecture figure](images/warp-execution.png).

```text
GPU launch  /  SM 124  /  CTA (0,0,0)  /  W0  /  tma_k_wait
                            12 lanes      [14,591, 16,769)   2,178 cycles
                                          Instructions  |  Dependencies
```

Cycles here are relative to the first recorded range in this CTA. W1–W3
have lifetime records only. W4 and W8 show overlapping work. The old
capture lacks the evidence to link the wait to a particular transfer.
Opening the dependency panel should explain that gap. Repeat with a
confirmed TMA transfer and jump from the wait return to the issue point
and back, retaining the selected occurrence.

## Implementation order

1. **Launch and SM navigation.** Extend the existing [exporter](../aiket/views/report.py)
   and [offline HTML](../aiket/views/report.html). Reuse [diagnostics](../aiket/analysis/diagnostics.py)
   for launch coverage and tail CTAs. Build a small launch index and embed
   details in separate per-CTA blocks in the same file. Parse only the index
   on entry and the selected CTA on demand. Keep zoom, phase statistics,
   time selection and peer comparison usable without a server. Verify that
   drill-down and back navigation preserve totals and the selected window.
2. **Exact event selection.** Carry the [decoder](../aiket/analysis/decode.py)'s
   matched start and end event positions through export. Identify a point by
   capture, CTA coordinates, local warp and event ordinal. Use both endpoints
   for an interval. Normalize the one-based range start order to the zero-based
   async event order once. Exercise nested ranges, repeated visits, adjacent
   boundaries and equal ns timestamps. Keep the existing CLI token as a time
   window. It can include several occurrences. Show event ordinals in the
   selected CLI output so an agent can identify the exact one.
3. **Original instructions.** Read the requested PC and actual probe boundary
   (`original_pc`) from [splice metadata](../aiket/instrumentation/standalone.py). Show any
   shift. For new captures, reuse the original disassembly at splice time
   and store one optional, versioned PC-to-SASS table per kernel. Reference
   it from all visits. For older captures use recorded evidence or a matching
   original cubin verified by existing identity metadata. Show source lines
   when available. If the mapping is unavailable, retain the recorded sites
   and explain what is missing. Label static instruction spans as such.
   Branches and predicates can change the executed path. Validate shifted
   and unshifted boundaries against the original disassembly.
4. **Follow dependencies.** Reuse [async analysis](../aiket/analysis/async_trace.py)
   in Python. For the full report, analyze one CTA at a time when automatic bindings are present,
   reusing decoded rows. Export compact event references from
   `Visit.dependencies()`. Keep explicit CTA subsets visibly scoped and
   support existing manual plans without requiring one. Test the same
   selection against the CLI and a hand-checked event sequence.

In the last step, distinguish two questions in the inspector.

| Question | Evidence and display |
| --- | --- |
| Which instruction supplies this operand? | Use decoded register reads and writes and [control flow](../aiket/isa/flow.py) to highlight an unambiguous definition and use within a straight-line basic block. Label this static relation separately. Leave ambiguous paths and memory aliasing unresolved. |
| Which operations did this wait confirm? | Link TMA issue or WGMMA groups to successful wait returns. Preserve all participating events and show slot, generation and release/reacquire when established. Follow links in either direction. Missing bindings, pending operations and incomplete groups get an explicit reason for `unknown`. |

Time overlap can guide inspection. It cannot justify a dependency arrow,
an exact hardware completion time or a claim of recoverable latency.
The initial scope needs no new device probes or scheduler simulation.

## Measurements to expose in the report

| Scope | Initial measures | Interpretation |
| --- | --- | --- |
| Whole kernel | Paired device latency change in µs and percent, MAD of paired changes, candidate ranking reversal | Use matched external measurements. Report unknown when unavailable. |
| Launch | Observed / expected CTAs and warps, peak active SMs, median-to-last CTA exit time | Use the full launch for the tail statistic. Flag incomplete coverage. |
| SM | CTA count, peak overlapping CTA lifetimes, last CTA exit | Compare work placement and finish times on the common time axis. |
| CTA | Entry offset, lifetime, per-site visit counts and last exiting warps | Compare entry and duration separately. Equal visit counts alone do not prove equal work. |
| Warp | Per-visit cycles, wait duration and the number of committed groups awaiting confirmation | Compare the same site and iteration. Do not add overlapping waits across warps. |

The proposed [WGMMA resource view](WGMMA_EXECUTION_PLAN.md#how-the-report-should-work)
adds Tensor Core work and completion bounds to the selected SM and CTA.

## Evaluating the refactor

Compare the two report revisions on the same captures. A local
export of the archived FA3 example produced 90,934,058 bytes of HTML for
132 CTAs, 1,584 warp rows and 1,478,656 intervals. The previous page parsed
all rows on load. Use this case to test whether deferred parsing actually
reduces first-open cost and how much work moves to the first CTA click.

| Measure | How to evaluate |
| --- | --- |
| Kernel perturbation | Compare warmed, order-balanced, paired whole-kernel timings on the same GPU and inputs. Record latency in µs, paired deltas, dispersion, probe placement and event count. Include lifetime-only, sparse and hot-loop layouts. Compare reference and candidate rankings with and without probes. Check numerical outputs. |
| Navigation and time fidelity | Compare per-SM CTA membership, warp counts, selected endpoint ordinals, cycles and ns against decoded records. Count mismatches and missing rows separately. Replay the copied CLI window and check that it contains the selected event. |
| Instruction accuracy and coverage | Among displayed mappings, count exact matches to independently checked original PCs and SASS. Also report mapped visits / all sampled visits and unique mapped sites / sampled sites, split by backend and metadata availability. |
| Dependency precision and recall | On hand-labeled cases count a match only for the correct source group and target returns in the same occurrence. Report correct / displayed groups and recovered / known groups separately for TMA and WGMMA. Count false links on insufficient evidence and list `unknown` reasons. Check static register links separately. |
| Diagnosis quality and effort | Give engineers and agents matched tasks in counterbalanced order. Record correct answers with supporting evidence / attempts, time to a correct answer, actions or CLI calls, and unsupported causal claims. Keep failures and timeouts visible. |
| Export and interaction cost | Record export wall time, file bytes, peak exporter and browser memory. On the same machine and browser, repeat cold opens and warm navigation. Report sample counts and p50/p95 to a usable overview, first CTA render, subsequent switches, zoom and dependency jumps. |

Include a short ordinary kernel, a persistent loop with repeated sites,
a specialized TMA/WGMMA kernel and a task-dispatch example. Test missing
metadata, incomplete groups and multiple ranks. Use small CPU fixtures
for edge cases, archived captures for realistic size and browser checks for
interaction. Mark synthetic cases explicitly. Compare equal scopes and
record unavailable features separately.

The diagnosis tasks are to distinguish late entry from a long lifetime,
locate a particular instruction in a repeated visit, and identify a confirmed
wait dependency or explain why it is unknown. Evaluate these separately
from kernel speed. Measure perturbation for each observation strategy, even
with unchanged register counts. Assess final performance on uninstrumented
binaries.
