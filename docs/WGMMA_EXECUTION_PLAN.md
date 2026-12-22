# WGMMA execution on the Tensor Core pipeline

**Implemented for H100 dense BF16 HGMMA with FP32 accumulation.** The
[interactive report](../GETTING_STARTED.md#interactive-report) shows work
and conditional completion bounds. Exact service timing remains experimental.
Selecting a wait in [the report](REPORT_PLAN.md) shows which groups it
confirms, how much work they contain and when that work could have finished.

Analysis runs offline with the existing bindings and probe budget.
Queue experiments and CUPTI collection stay in the research workspace,
consistent with the [product scope](ARCHITECTURE.md#explicit-non-goals).
The [arbitration and result visibility plan](WGMMA_ARBITRATION_PLAN.md)
tests which part of a longer wait can be attributed to contention.

## What the first evaluation established

Four archived FA3 runs from job 1061533 reproduced their old scores. With
only Activity anchors, shifting the whole modeled schedule by +2,048 ns
improved agreement in all four. Those clocks cannot validate fine timing.
Ten additional same-launch pairs from jobs 1086439 and 1086455 provide
independent SM activity edges and elapsed-cycle measurements. At roughly
1 µs per sample the device-wide activity MAE was 0.54–1.04 percentage
points over four runs. Exchanging equal-work groups between warpgroups
left the activity curve identical while violating recorded boundaries for
about 99% of groups. PM agreement alone cannot establish group ownership.

The [report exporter](../aiket/views/report.py) uses [static work](../aiket/placement/async_sites.py)
and [capacity bounds](../aiket/analysis/tensor.py) only. The H100 rate below is a
short-window capacity assumption. The hatched intervals are necessary
constraints. No particular service order is implied, and some instants
inside an interval may still be infeasible. Calibrating operand-specific
latency and determining temporal resolution on unseen launches remain open.

## What a group tells us

Count a collective once across its four warps. A marker before an MMA gives
a lower bound on its issue time. The commit marker follows the last MMA.
Work may already be executing by then. A successful
[wait N](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group)
confirms the older prefix. The newest N groups may already have completed.
Keep the existing count of **unconfirmed groups** separate from physical
queue occupancy.

For a proven instruction sequence, sum `2 × M × N × K` over its dense MMAs.
Divide by the assumed per-SM peak rate to express demand in **peak-equivalent
cycles**. Eight BF16 64×128×16 operations at 4,096 FLOP/SM/cycle give 512.
Queueing, gaps between issues and the delay until results are usable can
all change elapsed time at fixed demand.

Use the earliest member's pre-MMA clock as a conservative release and the
latest post-wait clock of the first confirming wait as a deadline. With
demand W and release r, the service end can be no earlier than r + W under
that capacity assumption. An interior marker can tighten the bound for
the remaining instructions. Include other work known to be due on that SM
before attributing spare capacity to a group. Report inconsistent bounds
and their size. Never move an estimate to the nearest observed endpoint.

## How to evaluate execution time

**The main test is whether the model locates Tensor Core activity in time
at fixed total work.** The available probes do not observe a physical start
or finish per MMA. Use independent measurements at three resolutions and
report the result of each test separately.

### 1. Identify service demand and visible completion

* **Demand.** Use the existing isolated H100 microbenchmarks with operands
  ready. Sweep operation count and commit grouping. Check emitted SASS,
  results and residency. Fit the slope of elapsed cycles against work for
  long runs. Report startup and drain separately. Test register/shared (RS)
  and shared/shared (SS) operands independently.
* **Completion.** Move an independent delay between the last commit and
  `wait 0`. Measure the actual delay. Subtract the matched already-drained
  wait reading for this experiment. Find the delay at which excess waiting
  disappears within repeat noise. Compare the predicted time to usable
  results with this transition interval. Vary the delay implementation
  to check whether the delay itself changes progress.
* **Contention.** Repeat with two warpgroups on one SM. Sweep their relative
  start, swap their order and include a non-overlap case. Compare both
  owners' waiting and final drain at equal work. A correct total can hide
  assigning the busy period to the wrong group.

### 2. Locate activity against an independent hardware signal

Begin with four 28-site FA3 captures from job 1061533. Both the original
and the stronger wait have 1 µs and 10 µs sampling runs. Each pairs
one pass of [CUPTI PM sampling](https://docs.nvidia.com/cupti/main/main.html#cupti-pm-sampling-api)
with a trace of the same launch. Reuse the archived bindings for these older
records. Job 1172149 has 30-site traces without matching PM samples.
Use them for bounds and wait tests only.

1. Produce one consistent service schedule per launch. Account for every
   collective once, respect SM capacity and report any work the old replay
   discarded at a wait. Per-wait predictions can revise earlier history.
   Joining those predictions would create an inconsistent timeline.
2. Isolate the launch and account for all tensor instructions. Align
   [SM clocks](../aiket/timeline/calibration.py) using independent anchors. Integrate
   the union of modeled busy intervals on each SM over each actual PM
   window. Aggregate across SMs with the counter's elapsed-cycle denominator.
   Compare with `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`.
   This device-wide signal counts active cycles. Keep it separate from
   peak-equivalent work. Never fit the clock offset or amplitude to it.
3. Report active-fraction MAE in percentage points, total active-cycle bias,
   and `Σ |predicted − observed| / Σ observed` over matched windows in cycles.
   Include idle windows, sample loss, stretched windows, coverage and scores
   at both ends of the clock-alignment uncertainty interval.
4. **Test temporal resolution.** Compare against uniform work distribution
   and schedules shifted in time at equal work. Use isolated trains of tensor
   operations separated by known idle gaps for a hardware check. Vary the
   gaps and phase. Report the smallest shift distinguishable from repeat
   noise and alignment uncertainty on held-out launches. Leave finer timing
   unresolved. The archived 1 µs runs have ±448 ns anchor brackets. Score
   the recorded window edges individually. Their median width is about 992 ns.
   At 1.83 GHz, 512 equivalent cycles are about 280 ns.
5. **Test attribution separately.** Swap owners while preserving the union
   of busy intervals. Even perfect aggregate agreement cannot distinguish
   those schedules. Use per-owner wait interventions to reject inconsistent
   orders. Retain the ambiguity if both fit.

### 3. Check individual groups and perturbation

| Question | Comparison and measurements |
| --- | --- |
| Can we recover omitted boundaries? | In job 1061583 hide six of eight MMA markers. Compare equal spacing, original instruction positions and encoded stall weights against the hidden pre-MMA clocks. Report signed error, MAE and p95 by ordinal. A physically sparser capture is a separate experiment. |
| Does a wait prediction survive a changed dependency? | Use the same FA3 path with `wait 1` and the one-bit `wait 0` intervention. At the chosen prediction time hide the target return and all later peer observations. Compare a constant wait, private service, shared service and the peer-progress model. Separate first QK, steady partial wait, steady drain and final PV. |
| Are estimates consistent and useful? | Report the fraction and magnitude of predicted completions later than the observed return bound, interval widths, supported groups / all groups and reasons for unknowns. Keep distinct schedules that fit the same evidence. A narrow interval inferred from a return cannot be validated by that same return. |
| Do the probes change the conclusion? | Follow the [perturbation plan](LOW_PERTURBATION_PLAN.md). Compare uninstrumented, lifetime-only, automatic and diagnostic layouts, with and without PM sampling where applicable. Check output, LSE, clocks, work distribution, local iteration spacing, paired whole-kernel overhead, effect bias and ranking reversal. |

Hold out whole launches, input sizes, relative phases and a second GPU
where available. Keep previously inspected cases labeled as retrospective.
Use randomized, reversed pairs on the same GPU and inputs. Resample launches
or rounds together. Report latency, TFLOPS and MFU on uninstrumented binaries.
If wait error improves while hardware agreement or bound violations worsen,
keep the timing estimate experimental.

## How the report should work

Keep GPU → SM → CTA → warp navigation. Add a **Tensor Core** row to the
selected SM's time axis. Expand it alongside the CTA warp lanes, keeping the
same window. This example uses the first loop PV in job 1172149's first
interleaved reference capture at S = 3712. Zero is the earliest PV marker.

```text
SM 128  /  CTA (0,0,0)  /  WG1                  relative SM cycles
W4–W7        first MMA     commit      wait 1           wait 0
             0…24          153…406     ends by 519      ends by 1068
WG1          QK confirmed at wait 1    PV confirmed at wait 0
Tensor Core  PV work 512 equivalent cycles     possible end [781, 1068]
Inspector    PV remaining at 519   [262, 512] equivalent cycles
```

QK could start no earlier than −243. By cycle 519 at most 762 equivalent
cycles fit. QK accounts for 512, leaving at most 250 for PV. This gives the
262 lower bound. Shade the **possible end** interval with hatching. Filling
the interval as busy time would misrepresent it. Two example schedules end
PV service at 797 and 925 while satisfying the same recorded boundaries.

* **SM overview.** Keep the CTA bars. Show supported and unknown group
  counts. The first version handles a complete, single-CTA-per-SM capture.
  For overlapping CTAs or a filtered capture retain local evidence and mark
  shared activity unknown. Never silently assign a whole SM to the selected CTA.
* **CTA detail.** Draw measured points and waits as today. Hatch conditional
  bounds on selection. In the research preview only, toggle a separate
  estimated service row labeled with the model and its assumptions. Break
  the row into segments by owner. Mark conflicts and leave unknown gaps
  blank. Use launch-relative ns across SMs and the existing unwrapped
  cycle axis within one SM. Reuse the same origin when zooming.
* **Bidirectional selection.** Selecting a wait highlights all and only the
  groups it confirms. Selecting a group reveals its four members, first MMA
  when recorded, original SASS, commit and first confirming return. A wait
  may confirm several groups or none. Keep unconfirmed groups distinct.
  Preserve occurrence, zoom and back navigation. A model never creates a
  dependency arrow. Copy the existing CLI window with observed endpoints.

## Implementation order and reuse

1. **Reproduce before porting.** In the sibling research workspace, reuse
   `low-perturbation-20261220.XXllFI/results/pv/examine.py` for `capacity`,
   `mma_times`, `fifo` and `prefix_finish`, plus `check.py` for the two
   schedules above. Reuse `h100-batch-20261210/production_score.py` and
   `hw-sim-step0-20261211/fa3_clock.py` for PM alignment and scoring. First
   plot predicted and measured busy fractions on identical windows for job
   1061533, including shifted controls and clock uncertainty. Run new
   controlled measurements only for questions those files cannot answer.
2. **Static work and dynamic identity.** Reuse [operand decoding](../aiket/isa/operands.py),
   [control flow and register definitions](../aiket/isa/flow.py) and
   [async discovery](../aiket/placement/async_sites.py) to qualify straight-line groups.
   Exclude commit-only instructions from FLOPs. Keep [operand holds](../aiket/isa/hazards.py)
   for safety. They cannot time partial completion. Resolve shapes and
   membership once per kernel from the [original instruction table](../aiket/instrumentation/standalone.py)
   and proven bindings. That table lacks encoded stall fields. Use the
   matching cubin for stall comparisons. Never infer stalls from text or
   dispatch by FA3 names or addresses.
3. **Calculate in Python.** Have the [CLI](../aiket/__main__.py) pass
   resolved static facts into
   [async analysis](../aiket/analysis/async_trace.py). Reuse `Plan`, `analyze_cta`,
   `collective_epoch`, `Visit.first_mma` and `Visit.dependencies()`. Identify
   each group by capture, CTA, warpgroup and its four commit event references.
   Automatic discovery adds first markers only when path and budget allow.
   A fifth marker is optional and absent by default. Test the whole-group
   bound with only the first marker. Without a first marker keep confirmed
   links and leave the timing unknown. Explain ambiguous paths, clocks or
   incomplete histories at selection. Require no hand-written plan.
4. **Integrate and test.** Extend [the exporter](../aiket/views/report.py)'s
   `pack_analysis` and `write_cta_blocks` with compact references and bounds.
   Retain only counts in the launch index. Reuse [the viewer](../aiket/views/report.html)'s
   event lookup, instruction inspector, dependency links and viewport.
   Include marker-only groups when deriving the cycle extent. Keep the
   current capture files and lazy CTA parsing. The browser only renders
   results. Keep the dependency and timing calculations in Python.
5. **Verify the interaction.** Extend [automatic binding](../tests/analysis/test_async_auto.py),
   [collective](../tests/analysis/test_async_trace.py) and [report](../tests/views/test_report.py)
   fixtures. Exercise repeated groups, shared commit/wait sites, partial waits,
   missing members, clock wrap, subsets and multiple ranks. In the browser,
   follow a group to its wait and back at two zoom levels. Compare the exact
   ordinals with the decoder. Record mismatches, false links, HTML size,
   export memory and p50/p95 open, switch and selection times against today's
   report on the same captures.
