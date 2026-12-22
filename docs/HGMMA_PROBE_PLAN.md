# Low-perturbation HGMMA probes on H100

**Implemented, opt-in.** SM90 [deferred and interleaved recording](../GETTING_STARTED.md#experimental-probe-scheduling)
can carry two timestamps across dense BF16 shared/shared (SS) HGMMA.
The default is immediate. The [H100 results](#5-h100-results) separate
agreement between layouts from agreement with an independent reference.
The measurements use the [current schedules](LOW_PERTURBATION_PLAN.md),
the [arbitration tests](WGMMA_ARBITRATION_PLAN.md#7-what-the-h100-tests-established)
and the [completion bounds](WGMMA_EXECUTION_PLAN.md).

## 1. Test how much a first marker predicts

Distinguish the first instruction of a contiguous sequence from the first
instruction of each commit group. A sequence can span several commits.
The address of the first instruction identifies a site. Its dynamic clock
precedes issue. Neither gives an observed Tensor Core start.

| Question | Minimum information to try | Limit |
| --- | --- | --- |
| How much work is there? | Executed path, proven shapes and count | Static work alone cannot establish dynamic visits. |
| When might isolated work finish? | First clock, work and a matched solo calibration | Requires continuous supply, ready operands and an idle resource. |
| When might both competitors drain? | First clocks of both, total work and matched overhead | Assumes no other work or idle intervals. Does not assign an owner. |
| Which warpgroup finishes first? | Compare sequence starts, group starts and a later progress marker | Leave overlapping or unobserved order unknown. |
| What completion can the trace establish? | Existing first, commit and confirming wait observations | A return supplies an upper bound. A partial wait only confirms the older prefix. |

Use [`wgmma_work`](../aiket/placement/async_sites.py) and [`TensorLayout`](../aiket/analysis/tensor.py)
on supported SM90 dense BF16 groups. Count a collective once across four
warps. At the H100 capacity assumption, eight N128 operations require
`8 × 64 = 512` peak-equivalent cycles. With earliest pre-clock L, `L + 512`
is a conditional lower bound. For a **prediction of drain return**, use
the last member's first clock P plus 512 and the matched solo residual.
Fit that residual as the median of `drain − P − 512` on separate solo
launches. It includes front-end and observation latency. Keep physical
completion, visibility and return distinct.

**Offline results.** On the two H100 near-synchronous 8+8 runs
(1176820 and 1176842), `min(P_A, P_B) + 1024 + mean(solo residuals)`
predicted the **later drain** with MAE 9.56 and 11.96 cycles. Using the
first clocks and isolated spacing in the previous FIFO estimate gave
per-owner MAE 54.45 and 52.58 cycles. In the sparse build of 1176820,
trials 0 and 13 with two MMAs per commit, wait 0, zero offset and
`flip=0` had the same eight first clocks relative to warp 0. Both had
their last drain at cycle 1,113. The B minus A drain gaps were −66 and
+130 cycles respectively.

The dense builds give the following order tests. Each marker needs all
four members. Predict at the first complete marker of either owner once
both starts are known. A prediction at or after the first return is late.

| Marker used for order | Wrong | Late | Total |
| --- | ---: | ---: | ---: |
| First MMA of the sequence | 959 | 0 | 5,982 |
| First MMA of the final commit group | 94 | 0 | 5,982 |
| Before the eighth MMA | 0 | 5 | 5,982 |
| After the final committed MMA | 0 | 94 | 5,982 |

Test the first and existing post-commit markers first. The post-commit clock
already reflects progress and may arrive too late. In the sparser builds
560 of 6,024 pairs were late at that cutoff. Both archived builds still
read a clock before the eighth MMA. Hiding it cannot establish the effect
of physically removing it. The offline scripts and scores are in
`aiket-research/wgmma-probes-20261221.fyLOxvy8/`.

## 2. Place the write after the last affected MMA

Start with a single straight-line commit group, no interior observations
and two existing boundaries. P precedes its first HGMMA. Q follows the
group's final HGMMA and can already be a wait-entry marker. The separate
return marker R stays at its original site.

```text
immediate     read P, write P | MMA … MMA | read Q, write Q          | wait | read R …
deferred      read P          | MMA … MMA | read Q, write P, write Q | wait | read R …
start only    read P          | MMA … MMA | write P                  | wait | reference R
```

The last row is a separate microbenchmark control. Hide R from prediction.
Use an unclocked post-drain registration in independent launches. Never
invent a Q event or silently remove a requested site. A start-only trace
cannot supply the [async decoder](../aiket/analysis/async_trace.py) with commits
and [confirming waits](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group).
Preserve the valid automatic bindings in product tests.

Check the **continuation from Q**. If another HGMMA follows in the same
sequence, even with padding or independent arithmetic in between, writing at
this intermediate commit or pairing with a pre-A2 marker still places the
store inside the competition. Count it as uncovered for this objective.
Use the two-MMA single commit as the first positive case and two consecutive
single-MMA commits as a separate test. If the latter needs more observations
than the pair can carry, retain the original records. Evaluate a sparser
diagnostic capture separately before considering more buffering.

To test the damaging pre-A2 placement directly, hold all sites fixed in
the archived `all` layout. Keep P immediate and the peer unchanged. Pair
the pre-A2 sample with the post-A2 sample so neither store can precede A2.
Compare against immediate stores at those same sites. Test removing the
pre-A2 site and the original five-site move separately. The current
greedy pairer must skip P → pre-A2 and leave the second site available.

## 3. Reuse the physical dependency analysis

**First candidate.** The saved single-commit 2+1 A path has 14 free GPRs
and five free predicates in the interval screen. The steady-state FA3 QK
path has 60 and four under its existing dynamic quota. In job 1172149,
withholding just its fifth marker from the existing bounds calculation
weakened 11 of 51,968 QK lower bounds and 11 subsequent PV bounds by at
most 38 cycles. Withholding the final PV fifth marker weakened 3,288 of
3,712 bounds. Use a separate sparse QK capture first. Keep the PV marker
as a diagnostic control. The PV path also uses register A and interleaved
descriptor updates, outside the first SS experiment.

1. **CPU feasibility.** Complete the resource screen with actual pairing
   on the resolved sites. Count requested intervals, whole-sequence
   coverage, dynamic visits and rejection reasons. Verify both immediate
   endpoints are safe first. The screen above does not prove emission.
2. **Qualify the span.** Extend [`pair_resources`](../aiket/instrumentation/schedule.py)
   only for positively decoded, unpredicated dense BF16 SS HGMMA in the
   first experiment. Reuse [operand tuples](../aiket/isa/operands.py), group
   boundaries and the current arithmetic checks. Test inert padding in
   the fixture explicitly. A descriptor contains brackets, so the existing
   arithmetic string check cannot qualify an HGMMA. Retain the unique
   fall-through path, no side entry, original control words and exact clock
   PCs. Exclude other memory operations, fences, waits, branches, register
   reallocations and unsupported forms inside the span.
3. **Keep the allocated register count.** Use the minimum guaranteed
   [register budget](../aiket/isa/roles.py) over P through Q. Subtract each
   interval's live and touched registers and predicates, ordinary scoreboard
   holds, slotless reads and writes, [open and committed tensor operands
   and future fence uses](../aiket/isa/hazards.py). Include initializing
   destinations even if logically dead. Commit preserves pending operands.
   Keep the existing conservative handling of partial waits. Reuse two
   available GPRs and two free predicates for the pair. Only P's sampled
   value and elected predicate need to survive the MMA sequence. Keep the
   existing uniform cursor. No extra allocation, spilling or new barriers
   on the application path.
4. **Emit with the current templates.** Keep `ELECT` and `CS2R` at the
   sample PCs. Use the actual store location for the free scoreboard slot.
   Preserve store-read retirement, bounds and cursor order. Test deferred
   first, then the existing interleaving of Q's tag with P's store. Keep
   SM90 stop mode, zero payload and no SYNC as the initial scope. The
   existing eligibility check covers the entire plan. A TMA address
   payload elsewhere can prevent pairing. Report safe immediate fallbacks
   separately. An unsafe site still fails.

## 4. Measure arbitration and measurement cost independently

Reuse `aiket-research/wgmma-share-20261221.je5VjUjh/`. Start with the
72-condition 2+1 scan, then the three-group reversal and 8+8. Carry useful
variants to separate CTAs on the same SM and then FA3. Keep raw experiments
in the research workspace.

| Comparison | What it isolates |
| --- | --- |
| No clocks or rank, headers only, rank only twice | Native device time, recorder setup and repeat variation |
| Equal-control NOPs, removed slots, register clocks only | Instruction placement and sampling cost |
| Same P/Q/R sites, immediate, deferred, interleaved | Write placement and the incremental benefit of ILP |
| Start only, boundaries, optional progress marker | Information lost and perturbation avoided by lower density |

Check final loaded SASS, original instruction order and controls, clock and
store positions, numerical outputs, exact per-warp event order, wrap and
overflow, unchanged register count, spills and residency. Extend the
[splicer tests](../tests/instrumentation/test_writeback.py) with tensor tuple and predicate
conflicts, live descriptors, partial waits, missing resources and an
intermediate commit. Preserve [offline/runtime parity](../tests/placement/test_site_plan.py).

Run 32 shuffled paired rounds per GPU. Swap physical assignments and arrival
directions. Keep graph nodes in the same round together. Compare every
requested condition before matching observed phase and member skew on
clocked arms. Use the independent rank after drain, retain mixed ranks
and repeat the post-drain delay scan. A probe can change return order
without changing grant order. Compare the four-member issue windows and
capacity exclusions at 0, 4, 8, 12 and 16 cycles, including unknown coverage.

Reproduce the 42/72 placement reversals and the zero reversals in the
rank-only repeats before attributing a change to scheduling. At requested
offset +28 the two immediate placements had the same 31-cycle first-clock
gap and opposite 64-cycle drain gaps. For each fixed-site arm count lost
and recovered rank agreements relative to the rank-only control. Test the
same direction on the second GPU. Report ties and immediate fallbacks
separately so dropping difficult cases cannot improve the score.

Report rank reversals against rank-only repeats, signed drain gap, per-owner
and latest-drain error, p50/p95, deadline violations and prediction lead.
Check Q to R and the next iteration for displaced work. With Q at wait
entry the Q-to-R interval includes both writebacks. Do not attribute
those cycles to waiting for the Tensor Core. Measure native
latency, throughput, MFU where defined and version ranking separately.
Use whole-round paired intervals and a second GPU. Prefer the sparsest
layout that preserves the desired answer within the measured uncertainty.
If moving the write changes order or removes the evidence needed to decide,
keep the result unknown and retain the current default.

## 5. H100 results

**Fixed sites.** The original five-site experiment places one of A's
clocks immediately before or after its second HGMMA. Both variants keep
the first clock and the return from wait-zero on A and B. When the last
clock before a commit has no matching post-commit site, the splicer can
hold both samples through the final instruction. It checks the extended
lifetimes, including the last accumulator tuple, and chooses the store
barrier at the actual writeback PC. No observation is added.

```text
pre     read P | A1 | read M | A2 | write P, M | ... | wait | read R
post    read P | A1 |          A2 | read Q | write P, Q | ... | wait | read R
```

Each condition has 32 shuffled rounds of 16 launches. Each launch ranks
the four warps of each group at a shared counter after the drain. A
condition needs a strict majority of all 512 launches with one group
entirely ahead of the other. The reference retains that registration and
omits all trace clocks. Both runs reproduced the same 42 conditions from
jobs 1176842 and 1176908. The reference repeats agreed on all 72.

| Five-site schedule | Pre vs post | Pre vs reference | Post vs reference |
| --- | ---: | ---: | ---: |
| Immediate | 42/72 | 40/72 | 2/72 |
| Deferred | 0/72 | 8/72 | 8/72 |
| Interleaved | 0/72 | 8/72 | 8/72 |

Counts are disagreements per device in jobs 1177535 and 1177571. All
conditions had a majority. The schedules with delayed stores recovered
the reference order for 40 of the original 42 and introduced six
disagreements among the other 30. B still writes immediately. Delaying
B's lone sample in a separate control brought back 12 placement flips.
That control stays outside the product. Changing only the suffix after
the drain can reverse registration. These results measure sensitivity
of the observed order and cannot establish a hardware grant sequence.

**Endpoints.** Jobs 1177613 and 1177631 physically kept only P and Q for
each group. The independent rank remained. All three schedules disagreed
with the reference in two conditions, both with tied first markers at
zero requested delay. The scheduler never drops interior sites. If A has
P, M and Q, it pairs M with Q. P still writes immediately. With all seven
sites present, delaying both eligible pairs left 40 disagreements.

**Long sequences.** In separate 8+8 source controls, a first-clock rule
misordered 854/6,422 and 857/6,398 close races. Using both first clocks
and the first complete post-commit marker gave 6,180 and 6,199 correct
early predictions with no observed errors. The other 213 and 244 arrived
too late. Return clocks were held out for scoring. Retain the confirming
wait for completion bounds. A commit marker alone cannot confirm a drain.

**Transfer.** On FA3 the stock and deliberately delayed PV cubins kept
168 registers. The 2+1 cubins kept 154. The 27-site capture with deferred
writes reversed the paired version ranking on both H100s at sequence
lengths 3,072, 3,712 and 4,096. The 22-site capture with all six interior
markers removed preserved the direction but understated the gap. Its
stock overhead was about 10%. Evaluate performance on uninstrumented
binaries. A shorter first-to-commit interval can move work to the next
interval, including any wait exposed by an earlier deferred barrier.

The interactive comparison, disassembly, rank calibration, separate-CTA
tests and timing tables are in the sibling research archive
`aiket-research/wgmma-deferred-20261221.KgydYSZ1/`. Start with
`index.html` or `RESULT.md`. The trace format and schedule version are
unchanged.
