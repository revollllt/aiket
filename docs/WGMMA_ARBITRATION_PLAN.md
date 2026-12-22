# H100 WGMMA arbitration and result visibility

**Question.** If a warpgroup waits longer for the same tile, did it submit
later, lose access to the Tensor Core pipeline, or wait longer for a usable
result? Start with dense BF16 `m64n128k16`, FP32 accumulation and operands
already resident. Keep the [report's completion bounds](WGMMA_EXECUTION_PLAN.md)
unchanged. Run the experiments in the sibling `aiket-research` workspace.

**Shared Tensor Core results.** In the [ordered competition tests](#6-separate-issue-order-from-arbitration),
the earlier issue window predicted the earlier completion whenever the
capacity bounds separated the contenders. [Results and limits](#7-what-the-h100-tests-established)
include an observer-induced reversal and the limits of this prediction for
longer streams. Hardware admission and grant times remain unknown.

**First H100 results.** The single-warpgroup calibration, bidirectional 1+1
scan and 4+1 test are complete. The full analysis and eight-warp viewer are in
`aiket-research/wgmma-competition-20261221.bWSAwj5X/{RESULT.md,index.html}`.
The train slope and aggregate counters agree on 64 active-equivalent cycles
per collective. With shared operands the effective readiness estimates were
120 cycles for one MMA and 312 for four in the same clock layout. The extra
56 cycles include submission and observation costs. The physical delay from
service completion to a usable result remains unknown.

For 4+1, moving a probe within the same binary could reverse the return
order even with equal probe counts. Compare each owner's return against a
matched control and check the order with clocks disabled before attributing
the difference to arbitration. Keep the report at completion bounds. The
prospective 8+8, two-CTA and FA3 transfer tests remain open.

The [evaluation design](#5-test-the-timing-model) includes a retrospective
8+8 check and specifies what a new run must distinguish. The scripts and
per-pair results are in `aiket-research/wgmma-evaluation-20261221.eoZEzzyL`.

## What can be measured

Keep the four members' SM clocks on one axis. Record the first pre-MMA marker
`p`, post-commit marker `c`, wait entry `w`, return `r`, and final drain.
Count one collective per four warps. Follow the
[PTX wait rule](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group).
With two committed groups, `wait 1` confirms the older group. The other may
already be complete. Drain with `wait 0` before reading shared accumulators.

| Quantity | Observable or contrast | Limit |
| --- | --- | --- |
| Submission | `c − p`, individual MMA markers and member skew | A pre-MMA clock precedes issue. Work can start before commit. |
| Execution demand | Slope of saturated train length against MMA count, cross-checked against aggregate Tensor active cycles | Peak-equivalent cycles measure work. Elapsed time from first to last service also includes gaps and other owners. |
| Queueing | Extra time for a one-MMA request with a competing peer, relative to matched solo and sham peers | Attributable to contention only if submission, progress and visibility controls hold. |
| Visibility | Earliest measured delay at which a confirming wait costs no more than a drained wait | Includes the observation path. A physical service end needs independent evidence. |

For one request let `a` be the time from the marker to eligibility, `q` the
queue delay, `s` the service time and `l` the time from service end to a
usable result. The effective readiness time relative to `p` contains
`a + q + s + l`. For a train, include gaps between service segments. A single
wait cannot separate these terms. Moving the entire service interval later
and shortening its final delay equally can leave every return unchanged.

## 0. What the archived runs establish

Paths below are relative to `aiket-research`. The paired analysis and
reproduction commands are in `wgmma-arbitration-20261221/RESULT.md`.

| Existing experiment | Reuse | Question left open |
| --- | --- | --- |
| `h100-batch-20261210/solo.cu`, `phase.cu`, `phase_score.py` | Jobs 1061368 and 1061360. One and two groups, 1/2/4 MMAs per group, wait thresholds 0/1. | Do the measured delays bracket the point where waiting disappears? |
| `h100-arbitration-20261210/burst.cu`, `arbitration.py` | Job 1061514. Eight MMAs per side, 1/2/4 per commit, both owners recorded. | Is the error in the last return, the identity of the earlier owner, or both? |
| `wgmma-async-20261209/probe.cu`, `delay/` | Long trains, final drains, parallel and serial peers, clocked and unclocked layouts. | Does the timing method change the order? |
| `h100-unit-semantics-20261210/wgmma.cu` | Job 1061215. Two CTAs on the same SM with overlap and separation. | Does the shared-service signature transfer across CTAs? |

The original scorers reproduced 4,320 phase predictions and 3,648 burst
scores. The paired replay kept the old 64 cycles/MMA, 66-cycle effective
tail and three-cycle wait floor. For each owner take the median of its
four final drain clocks. Compare the later of the two medians and their
signed difference. Keep the original holdouts and define near-synchronous
as a separation of at most 64 cycles between the two median first markers.
For 1061514 the old holdout uses two MMAs per commit or a requested offset
of ±96 cycles. For 1061360 it uses `wait 1` or offsets of ±96 or ±384 cycles.

| Retrospective near-synchronous pairs | Arrival proxy per MMA | Last drain MAE | Signed drain gap MAE | Wrong drain order |
| --- | --- | ---: | ---: | ---: |
| 1061514, eight MMAs per side | Median member | 13.5 | 110.3 | 17/71 |
| Same 71 pairs | Last member | 8.6 | 55.4 | 0/71 |
| 1061360, two groups per side | Median member | 15.7 | 160.4 | 52/63 |
| Same 63 pairs | Last member | 8.5 | 46.6 | 5/63 |

Timing errors are in SM cycles. The order of the last pre-MMA markers
alone gives the same order score as the last-member FIFO in these subsets.
In 1061514, **none of the 71 pairs** had all eight warps' last markers at
the earliest wait entry. The last marker arrived a median 412 cycles later.
Using only the latest member of the first MMA got 11 orders wrong. Even
reversing the median model's tie order changed its error count from 17 to 9.
These scores do not identify the hardware arbitration policy.

Two observations determine the first new controls.

* In `solo.sass` the first clock precedes the first HGMMA by 11 or 13
  intervening instructions, including descriptor setup and a warpgroup
  arrival. The old 66 cycles can include this front-end work. Compare a
  pre-MMA clock after setup with the original placement.
* At two MMAs per commit and requested offset zero, the two `burst.sass`
  bodies differ by one wait bit. Median absolute first-marker separation
  was 48.5 cycles for `wait 0` and 9 for `wait 1`. The only exactly shared
  signed offset was −48.5 cycles, with 29 and 6 pairs respectively. Both
  got the order right there. Match observed phase before attributing any
  difference to the wait.

## 1. Calibrate service demand and the visible completion point

1. **Vary work only.** Use the shared/shared (SS) helper in
   `h100-batch-20261210/matrix.cuh`. Repeat a fixed loop body for 16, 32 and
   64 MMAs with the same grouping and periodic waits as `probe.cu`, followed
   by a final drain. Compare a different grouping at equal total work. Keep the
   slope in cycles/MMA separate from startup and drain. A grouping-dependent
   slope or issue gaps make the slope an effective rate for that layout.
   Check the aggregate slope with repeated trains and idle gaps using
   `wgmma-async-20261209/pulse.cu` and the independent PM clock alignment
   in `hw-sim-step0-20261211/fa3_clock.py`. Treat 64 cycles/MMA as a
   prediction. For register/shared (RS) inputs, reuse the A operand
   helper in `hw-sim-context-20261212/rs/matrix_rs.cuh`.
2. **Vary wait placement only.** With one warpgroup and one commit, use
   `solo.cu` to move independent work between commit and `wait 0`. Measure
   both `w − c` and `x = w − p`. Start with the archived delays and bisect
   the transition in measured cycles. For four SS MMAs the median member
   gaps `w − c` were 81, 192 and 1,088 cycles, with waits of 196, 93 and
   3 cycles. The two stalled cases give medians of 272 and 282 cycles for
   `r − c − b`. Start around 260, 280 and 300 **measured** cycles after
   commit and expand until both sides are visible. Measure each gap per
   warp before taking the group median. Match the floor `b`
   with the same wait after a long delay. Cross-check the already-drained
   wait. Fit `r − w ≈ b + max(0, V − x)` per layout, with `V` the effective
   readiness time from the pre-MMA marker. Report the bracket
   between the last excess wait and the first sustained floor, with repeat
   uncertainty. Repeat the bracket with an independent arithmetic chain.
   Move the same delay before the first MMA as a control. Verify placement
   in SASS because the compiler moved this chain in an earlier experiment.
3. **Test the consumer.** After a legal drain, compare the same short
   arithmetic chain seeded from an accumulator or a ready register. Time
   through a dependent sink, keep the result live and check the output.
   Match the instruction sequence, register footprint and source banks.
   Compare the difference at short and long pre-wait delays. An excess here
   can reflect operand delivery or scheduling. Do not add it to the wait
   automatically or access an unconfirmed result.

## 2. Use the second warpgroup to locate contention

Keep a 256-thread CTA and two disjoint accumulator sets. First use one
MMA per side. Then let A submit four and B submit just one. Both wait
immediately for their own results. Move B from well before A to well after
it. Use the shared clock origin in
`phase.cu`, and score the actual offset `d = pB − pA`. Include A alone,
B alone, a peer doing only the delay/control path, and a separated pair
with both streams active. Swap physical warpgroup positions and mirror the
offsets. Check that delaying B leaves A's submission and return unchanged
on the trailing side before interpreting B as a probe.

Estimate B's extra time from the change in `rB − pB − bB` against the sham
peer at the same phase. Use this estimate only while the wait still stalls.
A wait at the floor only bounds readiness. Inspect `cB − pB`
and `wB − cB` separately to catch time moving into the submission path.

For a non-preemptive A train ending at `F_A` relative to `pA`, the extra
time for B should fall like `max(0, F_A − aB − d)`. Find the offset `K`
where this excess disappears on the trailing side. For one MMA per side,
start at signed offsets of 0, 32, 64, 96 and 192 cycles in both directions.
For longer trains center the sweep around the measured work of A and
retain a separated pair. Repeat with two and eight MMAs on A if needed. If
`K` increases in proportion to work and A remains unchanged, it estimates
when B can obtain the resource. A shifted A return, changing `cB − pB` or
a similar effect from the sham peer weakens that interpretation.

**Reciprocal check.** In the one-versus-one case reverse the offset in
the same binary. If admission costs stay fixed and service is exclusive,
the A-leading boundary is `K_AB = aA + sA − aB`. The B-leading boundary,
measured in the opposite direction, is `K_BA = aB + sB − aA`. Their sum
should be `sA + sB`, about 128 cycles under the 64-cycle hypothesis. If
the sum disagrees with the isolated estimate beyond measured uncertainty,
examine changed issue spacing and overlapping service first.

Compare A's independently measured `V_A` with `K_AB` on the same time
origin `pA`. Under this model `V_A − K_AB = lA + aB` up to observation
offsets. Holding B fixed can reveal changes in the effective tail across
A variants. Only quote an absolute
visibility delay if an independent bound on B's admission and measurement
offsets supports it. Otherwise report the combined interval and leave the
physical split unknown.

## 3. Discriminate arbitration rules at equal work

Reuse `burst.cu`. Start with the asymmetric 4+1 case, then return to 8+8.
In a separate control, delay only one of A's four warps before its first
MMA. Rotate the delayed warp and compare with delaying all four. Verify
that the other three keep their phase and every member still executes the
same collective sequence. If the median stays fixed and the last marker
moves, compare their predictions for both owners. A late downstream
marker can itself reflect contention, so repeat with just the first marker.

Select offsets where competing predictions disagree even after allowing
for member skew. Use the measured release pattern. First sweep around
coincidence and one service interval on either side. Refine only near a
change in order. Change group size at fixed MMA count, then change only
the wait threshold. Retain a final drain on both sides.

For example, suppose A's four requests become eligible at 0, 8, 16 and 24,
B's one at 48, and each occupies 64 cycles. A commits in pairs. All three
hypotheses keep the resource busy through cycle 320.

| Hypothesis | Service order | A ends | B ends | B queues |
| --- | --- | ---: | ---: | ---: |
| FIFO by eligible MMA | AAAAB | 256 | 320 | 208 |
| Switch at a committed group boundary when a peer is ready | AABAA | 320 | 192 | 80 |
| Switch after each MMA when a peer is ready | ABAAA | 320 | 128 | 16 |

These are illustrative service times. Apply the independently calibrated
observation model to each owner before comparing with returns. Do not
infer eligibility from a requested delay alone. If the differences vanish
under a plausible change of marker convention, retain the ambiguity.

## 4. Score and transfer

* Reuse `wgmma-pm-85LGpMkA/timing.py` for a consistent retrospective
  schedule per SM. For predictions at a wait, expose only events observed
  by that query. Keep later peer markers, the target return and the final
  drain hidden. Never join per-query forecasts into a service timeline.
* Track both owners' signed error, MAE and p95 absolute error, wrong and
  unresolved return orders, error in the signed gap and last drain, and
  the count and size of deadline violations. Keep per-warp clocks alongside
  the group statistics. An overlap between the two four-member return
  intervals leaves their order unknown. Report ties and missing cases.
  Compare with a simple marker-order prediction on the same eligible pairs.
  Separate the first wait's confirmed prefix from the eventual drain.
* Start with the previous sample sizes of 20 measured rounds for the solo
  sweep and 32 for close pairs. Warm up, interleave the wait thresholds, reverse
  or randomize matched conditions, and resample whole rounds
  with both owners together. Keep the first new asymmetric phase points
  and role swaps out of calibration. Verify the final SASS, register count,
  spills, SM placement, operand readiness and every accumulator result.
  Compare sparse, dense and unclocked forms for perturbation and ranking
  reversal. An unclocked run supplies whole-kernel time only.
* Transfer surviving predictions to the two-CTA control and FA3's original
  and stronger wait. Use the existing edge-aligned PM windows to check
  aggregate activity only. A model must explain both owners without
  violating shared capacity. If several schedules still fit, keep the
  [interactive report](../GETTING_STARTED.md#interactive-report) at bounds.

## 5. Test the timing model

Separate the events in the hypothesis from the evidence available to a
profiler. Use *admission* here to mean that a request can compete for the
resource. A particular queue structure is a hypothesis. The
[PTX group operation](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-commit-group)
identifies which requests a wait can confirm.

| Event | Experiment | What would challenge the model |
| --- | --- | --- |
| Issue | Hide interior pre-MMA markers, predict them from separate solo runs, then score the hidden clocks. Rotate the late member. | Similar first-clock offsets yield different progress. Report proxy error separately from true issue time. |
| Admission | Reverse a 1+1 pair. Sweep the arrival of a contender during a 4+1 train. Match the actual phase and compare with a delay-only peer. | The leading owner moves with the peer, or equal conditions give different estimates after swapping positions. Queue delay is then unresolved. |
| Execution | Compare the train slope and PM integral. Move an independent gap across a single commit group, keeping total work fixed. | The assumed capacity cannot fit the work before the observed drain, or predicted changes in activity disappear on independently aligned PM windows. |
| Completion | Predict each owner's first confirming wait and final drain on the same SM axis. Hide both returns when making the prediction. | A small last-drain error coexists with a large signed-gap error, wrong owner, or impossible confirmed prefix. |
| Visibility | Compare the wait transition and dependent consumer against a matched ready-register chain. | Shifting service and shortening the tail equally leaves every prediction unchanged. Report only the identifiable combined delay. |

**Within-group control.** Take four SS MMAs in one commit group. Move a fixed
amount of independent work from after the timed drain to after MMA k
(k = 1, 2, 3). Include the same work before the first MMA as a control.
Use the actual spacing from the first to the next pre-MMA marker after the
gap. Score the final return against a separate control with minimal spacing.
Keep the last MMA adjacent to the confirming wait. Work between the
last MMA and its wait can hide the response.

For a continuously supplied prefix, a prompt suffix and constant observation
costs, spacing g predicts elapsed service of
`max(4S, g + (4 − k)S)` under early progress. A group held until its final
request predicts a shift with the final request even for small gaps. Test
both sides of kS with S = 64 cycles, measuring actual spacing and checking
emitted instructions. A knee supports overlap and leaves the physical
admission and visibility times open.

**H100 result.** With 12 independent FADD instructions between the initial
warpgroup arrival and the first clock, the fitted knees were 64, 128 and
192 cycles. A finer sweep measured the first extra cycle at 51, 115 and 179.
By the fitted knee the drain already took seven additional cycles in each
case. Removing the lead shifted the fitted knees by 11 cycles. The spacing
g runs from the first pre-MMA clock to the pre-suffix clock. It includes the
prefix and observation costs.

Splitting the accumulator at the gap preserved the response. In a separate
nvcc binary, toggling the first post-gap MMA's `scale-d` predicate changed
the arithmetic result but left the measured spans equal in 2,496 paired
observations. Its knees were 60, 124 and 188 cycles. For BF16 `m64n64k16`,
four disjoint accumulators and one shared accumulator both gave 32, 64 and
96 cycles. These observations constrain the work model for one warpgroup.
They do not identify arbitration between warpgroups or the physical end of
execution. See the per-variant SASS and measurement tables in
`aiket-research/wgmma-progress-20261221.9Auh9kRz/index.html`.

**Predict from the available prefix.** Compare the first markers, the
earliest wait entry by any member, and the first complete set of four
pre-eighth markers in equal 8+8 trains. These cutoffs need not occur in that
order. Report how far each prediction precedes the first return. Include
simple controls using counts of complete markers or just the first and
eighth marks. A tie that changes the predicted order when the owners are
renamed is unresolved. Report both tie orders and coverage. Keep the full
replay separate.

**Transfer.** Use new launches and a second GPU. Swap physical positions,
balance both lead directions by measured phase, and leave entire layouts
and commit widths out of calibration. Recheck the same work with sparse
probes and a separate post-wait order observation with clocks disabled.
Masking recorded clocks cannot undo their perturbation. Score per direction
and resample paired rounds. Move to same-SM CTAs and then FA3 only with
predictions distinguishable from these simpler controls.

## 6. Separate issue order from arbitration

**Question.** Can work that passed the issue site later finish first while
both warpgroups compete for the same resource? If so, does the outcome
follow arrival, the previous owner, the commit boundary or the warp indices?
An issue site, admission to the resource, selection for service, completion
and return from a wait are five distinct events. The hardware selection
itself is hidden.

**Why change the experiment?** Rechecking the old 4+1 SS pairs with two
MMAs per commit, `wait 0` and 16–52 cycles of measured first-marker separation
gave two warnings. In 1174346 all 71 dense pairs had B's last post-commit
clock before A's earliest pre-fourth clock. B could finish first simply
because A was still issuing. In 1174428 only 10 of 81 lightweight dense
pairs had both a separated A-before-B issue window and both post-commit
clocks within the first 64 cycles. Requiring four cycles of slack on each
comparison left zero. Four cycles is a sensitivity check. The new runs
must estimate their own uncertainty. See
`aiket-research/wgmma-arbitration-20261221/issue-order/RESULT.md`.

### 6.1 Establish the order independently of the outcome

* Use a single CTA, warmed, disjoint SS operands and accumulators, and a
  common start after draining the warmup. Start with BF16 `m64n128k16`.
  Repeat the solo, delay-only peer and separated 1+1 controls for each
  layout. Measure the timing asymmetry of both paths and the scatter of
  repeated identical runs before inspecting the contested returns.
* At the SASS boundary keep all four clocks. Let L be the earliest
  pre-MMA stamp and U the latest stamp after the target HGMMA and before
  its wait. Call the front-end order A before B only if
  `U_A + e < L_B`. Reverse the comparison for B first. Overlap leaves the
  order unknown. Here e is the tolerance on the **difference**. Report
  coverage versus e and the largest slack each pair supports. Use the
  p95 absolute change in matched repeat differences as a noise reference.
  Vary the allowance for path bias and member skew. Unobserved admission
  can still change the order.
* Also impose a program order without reading a clock between contenders.
  In a dedicated variant all 128 A threads arrive at a fresh named
  [CTA barrier](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar)
  after A's last commit, before A waits. All 128 B threads synchronize on
  that same 256-thread barrier before B's first MMA. Use
  `barrier.cta.arrive` and `barrier.cta.sync` without `.aligned`, uniform
  within each warp, and distinct barrier IDs for other rendezvous.
  Reverse the roles. Check the final SASS for any intervening drain.
  This orders program points and can itself change timing.
* Repeat with an independent FADD sweep without the ordering barrier.
  Match actual phase and skew over the common range. Report requested
  offsets separately. Treat barrier-only outcomes as specific to that
  intervention.

### 6.2 First run 2+1, then use a third warpgroup

**Two warpgroups.** A issues A1 and A2 back to back. B issues B1. Start
with A1 and A2 on disjoint accumulators, then repeat with one shared
accumulator at the same register footprint. Aim to place B1 after A2
while work from A1 must still be outstanding. Require
`U_A2 + e < L_B1` and `U_B1 + e < L_A1 + S` in the timed test, with S the
locally checked capacity cost of one MMA. These tests establish an
opportunity for competition. Neither proves both requests are eligible.
Swap the two four-warp sets within the CTA. First target separations
of 0, S/4, S/2, S, 2S and 4S in both directions using the observed clocks.
Refine only offsets where predictions differ. If issue brackets overlap
or B consistently arrives too late, move to the longer C window.

Assume A1 runs first, equal 64-cycle slots and no idle gap. Times below
are illustrative service ends in cycles from the start of A1.

| Candidate when both are eligible | Service sequence | A ends | B ends | B − A |
| --- | --- | ---: | ---: | ---: |
| Preserve A2 before B1 | A1 A2 B1 | 128 | 192 | +64 |
| Give the other warpgroup the next slot | A1 B1 A2 | 192 | 128 | −64 |

Both finish the same total work at 192. Run A with two single-MMA commits
and with one two-MMA commit, holding the issue sequence fixed. A rule
that yields to a ready peer at each group boundary predicts A1 B1 A2
with two commits and A1 A2 B1 with one. Start with final drains only.
In a separate two-commit variant, `wait 1` followed
by `wait 0` provides a deadline for A1 and then A2. Keep accumulators
untouched until the drain. Check for a shift from adding the partial wait.

**Three warpgroups.** Give A and B one equal request each behind C. Use a
384-thread CTA. First try one warmed request on C, then a calibrated
`m64n256k16` request if the 64-cycle window is too short. Check register
allocation, spills, shared memory and actual issue windows again. Use a
separate rendezvous between C's commit and A/B's starts, or a free phase
sweep with C leading. Require C before both, ordered A/B windows, and
`max(U_A, U_B) + e < L_C + S_C`. Use the capacity test below to check C
finished first. With equal challengers costing S, a sufficient condition
is `D_C − L_C + e < S_C + S`. Otherwise retain alternative predecessors.
Compare C alone, C+A, C+B, A+B and C+A+B with the same delay paths.
If no window survives, report that limitation.

Number the three four-warp sets in CTA order 0, 1, 2. These labels do not
identify hardware schedulers. For each C, reverse which contender issues
first, then swap their code paths. Compare the following predictions when
both are eligible. The last column tests one explicit cyclic order.

| Previous owner C | Contenders | Front-end FIFO | Fixed lower index | Cyclic 0 → 1 → 2 → 0 |
| --- | --- | --- | --- | --- |
| 0 | 1, 2 | earlier of 1, 2 | 1 | 1 |
| 1 | 0, 2 | earlier of 0, 2 | 0 | 2 |
| 2 | 0, 1 | earlier of 0, 1 | 0 | 0 |

For a fixed predecessor, a winner that follows the issue reversal is
consistent with arrival order. The choice 1 over 2, 2 over 0, 0 over 1
despite reversing issue order contradicts any single static priority ranking
if both contenders are eligible. Also test reversed cyclic order. Vary the
predecessor duration at fixed A/B phase. If plausible admission skew can
explain the winner, the arbiter remains unknown. Keep interleaving or
overlapping service as alternatives when no exclusive-slot model fits.

### 6.3 Test completion with capacity, then test the observer

Use the [existing capacity bounds](../aiket/analysis/tensor.py) and the latest
post-wait clock D for each confirmed prefix. Set t0 to the earliest
pre-first stamp in the CTA. If a candidate completion order requires W
peak-equivalent cycles by D and `W > D − t0 + e`, reject it under the
capacity assumption. Include all work that must already have finished,
count each collective once and use only deadlines from that launch.

In a hypothetical 2+1 trace with t0 = 0, D(A1) = 110 and D(B1) = 174, a tolerance below
18 cycles rules out B1 before A1 (128 required) and B1 last (192 required).
This leaves A1, B1, A2 as the completion order. Interpreting it as a
grant order additionally requires serial, non-preemptive service. Without
the A1 deadline B1 could also have completed first. Keep all compatible
orders. No compatible order flags inconsistent assumptions or data.

1. Reuse `ordinal/` and `position/` from 1174404 and 1174470. Time the
   original without clocks or ranks. Separately use only the post-drain
   shared atomic rank, one lane per warp. Keep interleaved ranks unknown.
   Move a calibrated delay **after** either drain and **before** registration.
   Bracket where the order reverses in both directions. Verify no hoisting
   and calibrate the registration bias on matched controls. Delaying A by
   x shifts B minus A by roughly −x. Delaying B should reverse the slope.
   A mixed or nonmonotone crossing gives no reliable gap.
2. Compare ranks with endpoint clocks, register-only interior clocks
   stored after drain, and AIKET's immediate records. Move one probe at
   fixed count. Compare equal-control NOPs at the same PCs and separately
   remove the slots. Verify final SASS, dynamic counts, register use and
   all numerical results. Compare unclocked arms by randomized condition.
   Only timestamped arms permit additional matching on measured phase.
   Show both comparisons so that conditioning on phase cannot hide a shift.
3. Reuse `reader.py`, `response.py` and the archived `timing.fifo`. Predict
   from pre-wait information. Reserve deadlines for scoring.
   Compare predicted service differences with observed return differences
   after allowing for the offset of each matched solo path. Report raw
   values alongside corrected ones. Compare the clock-free ranks,
   each owner's return, signed gap, capacity violations and unknown rate
   by direction and layout. Show the fraction of all pairs with separable
   issue windows, a common contention window and a unique completion order.
   Report uninstrumented latency and
   ranking separately. Repeat 32 shuffled paired rounds and resample
   whole rounds. A layout-dependent reversal leaves the original grant
   order unknown.
4. Carry surviving alternatives to fresh 8+8 runs with both issue directions,
   the first/eighth-marker and progress-count controls, and a held-out GPU.
   Check same-SM CTAs and FA3 last. PM validates aggregate activity only.
   Keep the report at bounds when a timing offset, tie priority or another
   admissible schedule changes the conclusion.

## 7. What the H100 tests established

The data, final SASS, scripts and interactive report are in
`aiket-research/wgmma-share-20261221.je5VjUjh/{RESULT.md,index.html,REPRODUCE.md}`.
All counts below refer to dense BF16 SS with FP32 accumulation on H100.
Repeated launches within a graph share a condition.

* **2+1.** Where both A operations passed the issue site before B and all
  three issue windows fit inside the first 64 cycles, A completed before B.
  Changing the commit boundary, reusing A's accumulator or adding a partial
  wait preserved this outcome. The return gap was 64 cycles. The test cannot
  establish whether B was eligible when A2 was selected.
* **Reversing the challengers.** In job 1176838, one N256 predecessor and
  two N128 challengers gave 75,410 resolved observations out of 119,808
  at a four-cycle allowance. All 12 placement and direction combinations
  were represented. In 36,353 matched pairs with both directions resolved,
  switching the front-end order also switched the first completion, including
  12,899 pairs still resolved at 16 cycles. All six fixed priority rankings
  and both cycles scored 50% with equal weight per combination. This is
  consistent with early admission as well as FIFO service. Overlapping
  issue windows and the internal selection rule remain unresolved.
* **Observation changes the result.** In a targeted 72-condition sweep,
  moving one immediate AIKET record from after A2 to before A2 reversed the
  majority post-drain rank in the same 42 conditions on two GPUs. Moving
  only a register clock produced zero such reversals. Counts refer to the
  sweep, not the prevalence in applications. For separate CTAs on one SM,
  even the position of the first clock relative to `WARPGROUP.ARRIVE`
  materially changed the fraction of orders that could be resolved.
* **Transfer.** In two fresh near-synchronous 8+8 runs the order of the
  first markers mispredicted 959 of 5,982 drain orders. The first group
  with all four eighth markers had the earlier drain in all 5,977 cases
  with an early enough prediction. A more detailed FIFO estimate improved
  gap error on only one device at that cutoff. In ten archived FA3 launches,
  alternative owner assignments preserved the PM activity and introduced
  no new deadline violations. Continue to show observed issue and wait
  points and conditional completion bounds. A per-warpgroup service
  timeline would require additional evidence.
