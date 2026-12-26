# Low-perturbation instrumentation

**Experimental, opt-in.** [Run the three schedules](../GETTING_STARTED.md#experimental-probe-scheduling)
on the SM90 SASS recorder. Keep the
[existing report](REPORT_PLAN.md), site selection and trace format. The
question is whether changing the probe schedule preserves the local behavior
that led an engineer to choose an optimization.

For SM90 Tensor Core work, see the [HGMMA results](HGMMA_PROBE_PLAN.md#5-h100-results).
The same scheduler now supports dense BF16 SS HGMMA. Compare write
placement at fixed sites and the effect of removing interior clocks separately.
The [register budget experiment](PROBE_REGISTER_PLAN.md#h100-results)
recovered 82 of 168 scratch-limited pairs at +0. Moving a store across
a pending scoreboard wait could increase the enclosing interval even when
the loaded kernels had equal CTA capacity.

**First test case.** In an archived H100 FA3 capture, a straight-line
225-instruction arithmetic region has no interior entry or observation cut.
The current analyses leave at least two GPRs and two predicates available
across the region. That makes it a candidate for a scheduling experiment.
It does not prove timing safety or a performance gain.

## 1. Fix the observation, schedule the write

For an eligible pair of sites A and B, read the SM clock at the same two
boundaries in the original kernel. Hold A's timestamp in a free register until
B has been sampled. Write both records in observation order. Keep the original
instructions, their order and their scheduling controls intact. The existing
splicer still handles relocation.

```text
                       original code between A and B
Immediate    sample A   write A   [ application ]   sample B   write B
Deferred     sample A             [ application ]   sample B   write A   write B
Interleaved  sample A             [ application ]   sample B   encode A   store A   encode B   retire A   store B …
```

The last row illustrates one opportunity for instruction-level parallelism
(ILP). The actual order must respect the following dependencies in
[`build_record_words`](../aiket/instrumentation/probes.py).

- **Sample.** Keep `ELECT` and `CS2R` at each resolved site. Preserve each
  clock value until encoding, then its tag and elected predicate through
  store consumption. Keep the read ahead of the original instruction at
  that site. Independent arithmetic can run before A's tag is needed.
- **Encode.** `LEA` packs the timestamp and site ID. B's tag depends on B's
  clock, independently of A's cursor. A's bounds arithmetic uses the current
  cursor independently of the tag. Start A's encoding while B's timestamp
  becomes available. Then try B's tag calculation between A's `STG` and the
  instruction waiting on its read barrier.
- **Write.** Retain the store source wait, bounds check and conditional
  cursor increment. B uses the cursor *after* A's update, including when
  the buffer is full. Never assume the next address is always one record
  farther. A barrier on source consumption cannot establish memory completion.

Keep two distinct experiments. Deferral can remove the start store from the
timed interval. Interleaving can hide part of the wait after the store.
Compare interleaved against deferred with identical sample PCs, application
layout, register assignment and instruction count. This isolates scheduling
from the alignment change caused by moving A's write.

Moving instructions with the same stall fields may simply relocate the cost.
First compare schedules with unchanged probe controls. Separately try shorter
**probe-only** stalls where intervening independent instructions cover the
required separation on the target architecture. Keep existing spacing when
the latency is unqualified. Count neither instruction slots nor unrelated
runtime stalls as guaranteed cycles. Never pull an application wait forward
to make a measurement look shorter.

## 2. Reuse the splicer's analysis

Resolve the immediate probes first, including any existing legal window
shift. Hold their observation boundaries fixed for the experiment. Scan in
original PC order. Try the next two sites together and consume both on
success. Preserve existing pairs before retrying scratch shortages with
separate lifetimes. Both timestamps can span the final HGMMA or a blocking
NOP. Use distinct scratch GPRs and predicates until the stores consume them.

| Existing code | Check for a deferred pair |
| --- | --- |
| [Instruction effects](../aiket/isa/operands.py), [control flow and liveness](../aiket/isa/flow.py) | Require a unique fallthrough path from A through the boundary before B. No side entry into the interior or B. Check all original reads, writes and guards across the extended lifetime, including tuple operands. Use the splicer's payload-aware liveness. The report's register links alone cannot prove safety. |
| [Instruction families](../aiket/isa/opcodes.py) and [placement](../aiket/instrumentation/standalone.py) | Reuse the observation cuts and branch targets. Initially cross only qualified straight-line arithmetic without predication, control transfers, memory operations, synchronization, register allocation changes or intervening sites. A window that permits moving a site does not by itself permit carrying a timestamp. |
| [Register budgets](../aiket/isa/roles.py) and [hazards](../aiket/isa/hazards.py) | Intersect available registers separately from A and B through writeback using the guaranteed cap, ordinary scoreboard holds, pending tensor operands, future fence uses and existing slotless read/write holds. Preserve both clocks and predicates through the stores. Try +0 first and avoid predicate spills. |
| [Scoreboards](../aiket/isa/flow.py) and [control fields](../aiket/isa/common.py) | Allocate the store barrier where the store actually issues. Check read/write slots and wait masks there. Retire A's source reads before reuse. Exclude slot reclamation in the pilot. Preserve fixed-latency spacing, predicate readiness and the original instruction after the pair. |

**First implementation.** Restrict the experiment to `stop` plans in which
every site is an ordinary record without a payload. Dropping the empty
payload store does not need this. Each probe decides that for itself.
Use the same [encoders](../aiket/isa/emit.py) for both schedules.
Place the two fragments through the existing `insertion` map before
`entry_map` and `pc_map` are built. Never split a finished Cubin by a
fixed instruction count. Keep INIT, EXIT, SYNC, ring mode, payload recording
and SM120 on their current paths. Payload support later requires sampling
the value at the observation boundary or proving it unchanged until use.

If a pair fails the extra checks, preserve the safe immediate probes.
An unsafe original site still fails explicitly. Record the chosen schedule,
sample and store locations, resources and reason for falling back in the
experiment output. Keep `original_pc` tied to the sample. No new user-written
plan, simulator, global scheduler or trace records are needed.

## 3. Evaluate local perturbation

### Deferred CTA barriers

Follow a `BAR.SYNC.DEFER_BLOCKING` to its possible first blocking
instructions. Compare the original path with the path through the
**actual** probe stores. The requested schedule can fall back at one site
and succeed at another. Check the clock and store separately.

In a controlled H100 test, four warps reached a named barrier before the
other four. A clock read in the early arm returned at 695.5 cycles from
its reference. Placing the recorder's two-cycle `ELECT` first gave 697.5
cycles. Placing a two-cycle plain `NOP` first gave 2,292. Both devices
agreed after swapping roles and reversing test order. Changing the
barrier to blocking `BAR.SYNC` made all three reads late. These controls
qualify only the [tested SM90 forms](isa_notes/sm90.md#interpreting-scheduling-marks).

With complete probes, A and B sampled the same two boundaries after 8
and 24 additions. A separate clock C preceded the original blocking
NOP. An outer read Q after all 96 additions ran in separate launches
with C left in place. The table gives median SM cycles on H100
across 192 launches per condition, with each launch reduced over its
four early warps. All images used 122 registers.

| Barrier | Writeback | A to B | B to C | Start to C | Start to Q |
| --- | --- | ---: | ---: | ---: | ---: |
| Deferred | No probes | — | — | 103 | 1,996.25 |
| Deferred | Immediate | 1,755 | 43 | 1,839 | 2,150.5 |
| Deferred | Just after B | 72 | 1,654 | 1,767 | 2,076 |
| Deferred | After the original NOP | 72 | 6 | 119 | 2,076 |
| Deferred | Interleaved after the NOP | 72 | 6 | 119 | 2,075 |
| Blocking | Immediate | 110 | 43 | 1,877 | 2,189.5 |
| Blocking | Just after B | 72 | 81 | 1,877 | 2,189.5 |

Writing just after B moved most of the wait past B. Moving the stores
past the NOP reduced C's displacement from 1,664 to 16 cycles. Q still
had about 80 cycles of overhead. Subtracting a fixed cost would miss
the local change. The FA3 trace alone cannot establish whether its
barrier was still pending.

The final H100 run used the product splicer. Both the static and native
life-range decoders reproduced the same six instrumented images. The
product reader recovered 24 warp intervals from six saved launches.
All matched the independently decoded clock tags in the launch harness.
See the controlled runs in `aiket-research/issue-fidelity-20261221.owvPJgBU`
(jobs 1179372, 1179423 and 1179574).

For an already eligible arithmetic pair the splicer checks the original
path from B to the first unmarked blocking NOP. It can cross the same
qualified register arithmetic and the tested 32-bit SM clock read.
Predication, marks, other sites, control flow and unknown forms end the
search. The entire extended interval must pass the existing resource
checks with the same registers, predicates and store slot. Otherwise
the pair keeps its earlier writeback. Immediate mode and HGMMA pairing
stay unchanged.

### Independent enclosing interval

**Use an independent enclosing interval.** In dedicated diagnostic captures
keep sparse outer markers P and Q on the immediate path, excluded from pairing.
Place P before A and Q after both record writes and a following region of
useful work. Choose a common path and count unmatched exits separately.
Compare the same work under these conditions.

| Run | What changes | What it measures |
| --- | --- | --- |
| Uninstrumented and lifetime-only | Original kernel, then INIT/EXIT only | Native device latency and the cost of recording lifetimes |
| P, Q only | Add common outer markers | Reference distribution for the enclosing interval |
| P, A, B, Q immediate | Add the current pair | Incremental effect of the pair |
| Same sites, deferred | Move A's write past B's clock | Whether cost moves from A–B into B–Q |
| Same sites, interleaved | Change only the order of independent probe work, then test control changes separately | Additional benefit of ILP over deferral |

Track P–A, A–B, B–Q and P–Q per visit before taking quantiles. Check that
the three consecutive spans sum to P–Q on the same warp. A shorter A–B with a longer
B–Q and unchanged P–Q is evidence of displaced work. Check the next
iteration and CTA exit for effects that escape Q. Repeat with a second
outer-marker placement. Keep this diagnostic layout separate from timing
the proposed production layout without P and Q.

Match by original work, path and iteration payload when available. In a
persistent kernel the same CTA coordinates can process different tiles.
When exact matching is impossible, compare distributions within equal-work
groups and report coverage. Use cycles within one SM and calibrated ns for
cross-SM comparisons. Retain incomplete, overflowed, ambiguous and unmatched
counts. Do not infer uninstrumented local times from one trace.

| Question | Measures |
| --- | --- |
| Did execution change locally? | Reuse [visit and peer diagnostics](../aiket/analysis/diagnostics.py). Within each workload group, compare p50 and p95 interval cycles, successive iteration spacing, latest minus earliest warp arrival, and first/steady/last visits. Compare against repeat-to-repeat variation under the same schedule. |
| Did the pipeline change? | Reuse [async analysis](../aiket/analysis/async_trace.py) for identical existing wait observations. Compare wait unions, outstanding depth, confirmed groups, unmatched events and slot reuse where available. Compare CTA work distribution and exit tails. Missing async evidence stays unknown. |
| Would we make a different decision? | Apply the same reference and candidate change under each layout. Check signed local deltas, whole-kernel effect bias and ranking reversals. Include a no-change control. |

For layout L and version v, let `T(L,v)` be one round's whole-kernel device
time, with `U` uninstrumented. Compute each difference **within a round**
before aggregating. Reuse [paired timings](../aiket/views/report.py) for latency,
overhead, dispersion and ranking. Compute the additional bias in the
experiment analysis.

```text
overhead(L,v) = T(L,v) / T(U,v) − 1
effect(L)     = T(L,candidate) − T(L,reference)
bias(L)       = effect(L) − effect(U)
```

For P–Q, use the outer-only observations in place of U. For example, compute
the per-launch median P–Q cycles at fixed work. Subtract reference from
candidate, then subtract the same difference under outer-only recording.
Compare A–B only between layouts that record it. A sign flip across those
layouts signals sensitivity. The uninstrumented run establishes only the
whole-kernel direction. Report **better, worse or unknown** for each schedule.
Keep the result unknown when noise obscures the effect or the evidence
disagrees. Do not subtract a constant cost per probe.

## 4. Work order and decision

1. **CPU feasibility.** Count eligible static pairs and the dynamic visits
   they cover on archived traces. Report why pairs fail. Start with a short
   arithmetic kernel and the straight-line FA3 arithmetic interval. Include
   a branch, occupied scoreboard, scratch clobber and async boundary as
   negative cases. If hot paths have negligible coverage, revisit placement
   before adding more schedules.
2. **Emission and correctness.** Implement immediate and deferred emission
   first, then interleaving. Extend [splicer tests](../tests/instrumentation/test_writeback.py)
   and [decode tests](../tests/timeline/test_events.py). Check original
   instruction order, relocation, clock placement, record order, last free
   slot, full buffer, overflow and clock wrap. Compare register counts and
   disassembly. Run numerical and trace checks on device before timing.
3. **Matched GPU experiments.** Test a short arithmetic kernel, a persistent
   loop and warp-specialized FA3, including the previous PV scheduling
   change at several sequence lengths. Check that identical fixed async
   sites survive on both sides. If a payload disqualifies the entire plan,
   report that coverage gap and defer the async comparison. Use the same
   GPU, process, inputs, stream, launch configuration, buffer preparation
   and timing method. Warm up,
   randomize layout order, reverse within rounds and retain raw samples.
   Include a register-renaming control and inspect instruction alignment.
   Moving stores can change fetch alignment even with equal instruction
   counts. Repeat across inputs and launches. Resample whole rounds or
   launches for uncertainty, keeping correlated warps together.
4. **Review before changing defaults.** Report eligibility, local sensitivity,
   correctness, paired overhead, effect bias and reversals together. Include
   uninstrumented latency in µs, TFLOPS and MFU where defined. Expand support
   only where the results justify it. Keep the immediate schedule available.
   The earlier H100 experiment shortened measured arithmetic intervals while
   one sparse layout increased whole-kernel latency. A shorter reported
   interval alone cannot justify a default change.
